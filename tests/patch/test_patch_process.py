"""The processing methods of `seis.Patch`, `patch.tr` and the response
removal: what dasrust computes is dasrust's to test, against DASCore; here
each argument has to arrive, and the results to be SciPy's and ObsPy's."""

from __future__ import annotations

import copy
import warnings
from fractions import Fraction

import numpy as np
import obspy
import pytest
import scipy.signal as sig
from obspy.core.inventory import PolynomialResponseStage, Response
from patch_helpers import START, make_patch, verticals

import seis
import seis.warnings as sw

RATE = 100.0


def noise(dims=("channel", "time"), dtype="f8", n=2000) -> seis.Patch:
    """Two channels of noise over a trend at 100 Hz."""
    rows = np.random.default_rng(3).normal(size=(2, n)) + np.linspace(-1, 2, n)
    coords = {
        "channel": seis.get_coord([0.0, 25.0], units="m"),
        "time": seis.get_coord(start=START, step=0.01, shape=n),
        "station": ("channel", ["ANMO", "COLA"]),
    }
    data = (rows * 100).astype(dtype)
    return seis.Patch(data, coords, ("channel", "time")).transpose(*dims)


def close(patch, expected, rtol=1e-9):
    expected = np.asarray(expected)
    np.testing.assert_allclose(
        patch.data, expected, rtol=0, atol=rtol * np.abs(expected).max()
    )


def butter(band, kind, corners=4):
    return sig.butter(corners, band, kind, fs=RATE, output="sos")


class TestPassFilter:
    @pytest.mark.parametrize(
        ("band", "expected"),
        [
            ((1.0, 10.0), ([1, 10], "band")),
            ((1, 10), ([1, 10], "band")),
            ([1.0, 10.0], ([1, 10], "band")),
            ((None, 10.0), (10, "low")),
            ((..., 10.0), (10, "low")),
            ((5.0, None), (5, "high")),
            (((5.0, "Hz"), None), (5, "high")),
            (((0.1, "s"), (1.0, "s")), ([1, 10], "band")),
            ((None, np.timedelta64(200, "ms")), (5, "high")),
            (((200, "ms"), None), (5, "low")),
        ],
    )
    def test_bands(self, band, expected):
        patch = noise()
        expected = sig.sosfiltfilt(butter(*expected), patch.data)
        close(patch.pass_filter(time=band), expected, rtol=1e-6)

    def test_options(self):
        patch = noise(dims=("time", "channel"))
        out = patch.pass_filter(corners=2, zerophase=False, time=(1.0, 10.0))
        assert out.dims == patch.dims
        expected = sig.sosfilt(butter([1, 10], "band", 2), patch.data, axis=0)
        close(out, expected)
        assert out == patch.pass_filter(2, False, time=(1.0, 10.0))

    def test_result(self):
        patch = noise(dtype="f4")
        before = patch.data.copy()
        out = patch.pass_filter(time=(1.0, 10.0))
        np.testing.assert_array_equal(patch.data, before)
        assert out.dtype == "f4" and not out.data.flags.writeable
        assert out.get_coord("time") == patch.get_coord("time")
        assert out.get_array("station").tolist() == ["ANMO", "COLA"]
        assert "pass_filter" in out.attrs["history"][-1]
        assert noise(dtype="i4").pass_filter(time=(1.0, 10.0)).dtype == "f8"

    @pytest.mark.parametrize(
        ("band", "match"),
        [
            ({}, "name one dimension"),
            ({"time": (1, 10), "channel": (1, 2)}, "name one dimension"),
            ({"time": 10.0}, "not a band"),
            ({"time": (10.0, "Hz")}, "not a band"),
            ({"time": (None, None)}, "not a band"),
            ({"time": (1.0, 10.0, 20.0)}, "not a band"),
            ({"time": ("1", None)}, "neither a number"),
            ({"time": ((1.0, 2.0), None)}, "neither a number"),
            ({"time": (START, None)}, "neither a number"),
            ({"time": (1.0, 10.0), "corners": -1}, "corners: -1 is less than 1"),
            ({"time": (1.0, 60.0)}, "60.0"),
        ],
    )
    def test_refusals(self, band, match):
        with pytest.raises(ValueError, match=match):
            noise().pass_filter(**band)

    def test_uneven_times(self):
        patch = seis.Patch(np.arange(4.0), {"time": [0.0, 1.0, 2.0, 5.0]}, "time")
        with pytest.raises(ValueError):
            patch.pass_filter(time=(0.1, None))


class TestOthers:
    def test_notch_filter(self):
        patch = noise()
        expected = sig.filtfilt(*sig.iirnotch(20.0, 30, RATE), patch.data)
        close(patch.notch_filter(q=30, time=20.0), expected, rtol=1e-6)
        close(patch.notch_filter(30.0, time=(0.05, "s")), expected, rtol=1e-6)
        with pytest.raises(ValueError, match="neither a number"):
            patch.notch_filter(q=30, time=(1.0, 2.0))
        with pytest.raises(ValueError):
            patch.notch_filter(q=30)
        for q in (0, -30, np.nan, np.inf):
            with pytest.raises(ValueError, match=r"q: .* is not above zero"):
                patch.notch_filter(q, time=10.0)

    def test_wrong_amounts(self):
        patch = noise()
        for wrong in (np.nan, np.inf, (np.nan, "Hz")):
            with pytest.raises(ValueError, match=r"time: .* is not finite"):
                patch.notch_filter(30, time=wrong)
            with pytest.raises(ValueError, match=r"time: .* is not finite"):
                patch.pass_filter(time=(1.0, wrong))
        with pytest.raises(ValueError, match='time: the units "bogus" are not known'):
            patch.pass_filter(time=((1.0, "bogus"), None))
        with pytest.raises(ValueError, match=r"window: 3\.4 is not a number"):
            patch.normalize("time", window=3.4, samples=True)
        with pytest.raises(ValueError, match="corners: 0"):
            patch.pass_filter(corners=0, time=(1.0, None))
        for wrong in (["time", 1], 3):
            with pytest.raises(TypeError, match="dim: "):
                patch.integrate(wrong)
            with pytest.raises(TypeError, match="dim: "):
                patch.differentiate(wrong)

    def test_trends(self):
        patch = noise()
        close(patch.detrend("time"), sig.detrend(patch.data))
        mean = patch.data - patch.data.mean(axis=1, keepdims=True)
        for out in (patch.detrend("time", "constant"), patch.demean()):
            close(out, mean)
        close(patch.demean("channel"), patch.data - patch.data.mean(axis=0))
        close(patch.standardize("time"), mean / patch.data.std(axis=1, keepdims=True))
        with pytest.raises(ValueError, match='type: "simple" is not one of "linear"'):
            patch.detrend("time", "simple")
        with pytest.raises(ValueError, match="depth"):
            patch.demean("depth")

    def test_normalize(self):
        patch = noise()
        x = patch.data
        for norm, by in {
            "l1": np.abs(x).sum(axis=1, keepdims=True),
            "l2": np.sqrt((x**2).sum(axis=1, keepdims=True)),
            "max": np.abs(x).max(axis=1, keepdims=True),
            "bit": np.abs(x),
        }.items():
            close(patch.normalize("time", norm), x / by)
        close(patch.normalize("time"), patch.normalize("time", "l2").data)
        gain = patch.normalize("time", window=0.5)
        # (0.5 s are 50 samples, raised to the next odd number)
        assert gain == patch.normalize("time", window=(500, "ms"))
        assert gain == patch.normalize("time", window=51, samples=True)
        level = np.sqrt(np.convolve(x[0] ** 2, np.ones(51) / 51, "valid"))
        np.testing.assert_allclose(gain.data[0, 25:-25], x[0, 25:-25] / level)
        with pytest.raises(ValueError, match="norm"):
            patch.normalize("time", "l3")

    def test_taper(self):
        ones = seis.Patch(np.ones((2, 2000)), noise().coords, ("channel", "time"))
        out = ones.taper(time=0.05).data[0]
        ramp = out[:100]
        assert ramp[0] == 0 and (np.diff(ramp) > 0).all() and ramp[-1] < 1
        assert (out[101:-101] == 1).all()
        np.testing.assert_allclose(out, out[::-1], atol=1e-12)
        start = ones.taper(time=((1.0, "s"), None)).data[0]
        np.testing.assert_allclose(start[:1000], out[:1000], atol=0.01)
        assert (start[1000:] == 1).all()
        assert ones.taper(time=np.timedelta64(1, "s")) == ones.taper(time=(1.0, "s"))
        stop = ones.taper("triang", time=(None, 0.1)).data[0]
        assert (stop[:1700] == 1).all() and (np.diff(stop[-199:]) < 0).all()
        both = ones.taper(time=(0.05, 0.1)).data[0]
        assert (both[:99] < 1).all() and (both[-199:] < 1).all()
        for wrong in ({"time": (None, None)}, {}, {"time": "x"}):
            with pytest.raises(ValueError):
                ones.taper(**wrong)
        with pytest.raises(ValueError, match="window_type"):
            ones.taper("cosine", time=0.1)

    def test_calculus(self):
        patch = noise().update_attrs(data_units="m/s")
        x = patch.data
        rate = patch.differentiate("time")
        close(rate, np.gradient(x, 0.01, axis=1, edge_order=2))
        assert seis.get_coord([1], units=rate.attrs["data_units"]) == seis.get_coord(
            [1], units="m/s^2"
        )
        area = patch.integrate("time").data
        np.testing.assert_allclose(
            np.diff(area), (x[:, 1:] + x[:, :-1]) / 200, atol=1e-9
        )
        assert (area[:, 0] == 0).all()
        whole = patch.integrate("time", definite=True)
        assert whole.shape == (2, 1)
        close(whole, area[:, -1:])
        wide = patch.differentiate("time", step=2).data[:, 10]
        np.testing.assert_allclose(wide, (x[:, 12] - x[:, 8]) / 0.04)
        both = patch.integrate(["channel", "time"])
        assert both == patch.integrate(None)
        assert both == patch.integrate("channel").integrate("time")
        for step in (0, -1):
            with pytest.raises(ValueError, match=f"step: {step}"):
                patch.differentiate("time", step=step)
        with pytest.raises(TypeError, match="positional"):
            patch.differentiate("time", 2)  # (DASCore's order)

    @pytest.mark.parametrize("name", ["differentiate", "integrate"])
    def test_calculus_of_unknown_units(self, name):
        patch = noise().update_attrs(data_units="COUNTS")
        with pytest.raises(ValueError, match=r'data_units: .*"COUNTS".*update_attrs'):
            getattr(patch, name)("time")
        distance = seis.get_coord([0.0, 1.0, 2.0], units="paces")
        patch = seis.Patch(np.ones(3), {"distance": distance}, "distance")
        patch = patch.update_attrs(data_units="m")
        with pytest.raises(ValueError, match='distance: the units "paces"'):
            getattr(patch, name)("distance")

    @pytest.mark.parametrize("ends", [(1.0, 50.0), (50.0, None), (None, 50.0)])
    def test_a_band_up_to_nyquist(self, ends):
        """Is refused with that frequency and the channels that have it."""
        patch = make_patch()  # 100 Hz
        said = (
            r"the band reaches the Nyquist frequency of IU\.ANMO\.00\.BHZ and \d "
            r"more, 50 Hz: use a lower corner, or a high-pass"
        )
        with pytest.raises(ValueError, match="^" + said):
            patch.pass_filter(time=ends)
        with pytest.raises(ValueError, match="^patch 1: " + said):
            seis.Spool([patch.resample(time=0.005), patch]).pass_filter(time=ends)
        with pytest.raises(ValueError, match="^" + said):
            patch.tr.filter("bandpass", freqmin=1.0, freqmax=50.0)
        bare = seis.Patch(patch.data, {"time": patch.coords["time"]}, ("x", "time"))
        with pytest.raises(ValueError, match="Nyquist frequency, 50 Hz"):
            bare.pass_filter(time=ends)
        # (one along anything but dates has no frequency in Hz)
        for dim, labels in (("distance", np.arange(100.0)), ("time", np.arange(100))):
            other = seis.Patch(patch.data, {dim: labels}, ("x", dim))
            with pytest.raises(ValueError, match="0 < Wn < 1"):
                other.pass_filter(**{dim: (0.1, 0.5)})

    def test_an_empty_patch(self):
        """As of a time given in seconds of the record."""
        empty = make_patch().select(time=(10, 20))
        with pytest.raises(ValueError, match="time has no samples: the patch is empty"):
            empty.pass_filter(time=(1.0, 10.0))

    def test_a_lazy_patch_stays_lazy(self, tmp_path):
        make_patch().to_obspy().write(tmp_path / "a.mseed", "MSEED")
        (patch,) = seis.spool(tmp_path / "a.mseed")
        out = patch.demean()
        assert not patch._raw.is_loaded
        assert out == patch.load().demean()


@pytest.mark.parametrize(
    ("method", "kwargs", "name"),
    [
        ("interpolate", {"time": None, "kind": "linear"}, "kind"),
        ("resample", {"time": 0.02, "window": "hann"}, "window"),
        ("stft", {"time": 0.5, "detrend": True}, "detrend"),
        ("correlate", {"seed_id": None, "other": None}, "other"),
        ("whiten", {"time": None, "smooth": 1.0}, "smooth"),
        ("pass_filter", {"depth": (1.0, 10.0)}, "depth"),
        ("notch_filter", {"q": 30, "time": 5.0, "order": 2}, "order"),
        ("taper", {"time": 0.1, "p": 1}, "p"),
        ("decimate", {"time": 2, "copy": True}, "copy"),
        ("stalta", {"time": (0.1, 0.5), "kind": "z"}, "kind"),
    ],
)
def test_an_argument_there_is_not(method, kwargs, name):
    """Named, and not taken for a dimension."""
    match = rf"^{method}: '{name}' is neither an argument nor a dimension of .*seed_id"
    with pytest.raises(TypeError, match=match):
        getattr(make_patch(), method)(**kwargs)


def test_a_water_level_needs_a_width():
    """It is a part of the largest smoothed amplitude."""
    with pytest.raises(ValueError, match=r"^water_level: needs .* smooth_size=0.05$"):
        make_patch().whiten(time=None, water_level=0.1)


class TestDascore:
    """DASCore's data, attrs and coordinates, where it is installed."""

    @pytest.mark.parametrize(
        ("name", "args", "kwargs"),
        [
            ("pass_filter", (), {"time": (1.0, 10.0)}),
            ("pass_filter", (2, False), {"time": (None, 10)}),
            ("pass_filter", (), {"channel": (0.005, None)}),
            ("notch_filter", (30.0,), {"time": 20.0}),
            ("detrend", ("time",), {"type": "constant"}),
            ("demean", (), {}),
            ("standardize", ("channel",), {}),
            ("normalize", ("time",), {"norm": "max"}),
            ("normalize", ("time",), {"window": 2.0}),
            ("taper", (), {"time": 0.1}),
            ("taper", ("parzen",), {"time": (None, 0.1)}),
            ("differentiate", ("time",), {"step": 3}),
            ("integrate", (("time",),), {"definite": True}),
            ("whiten", (), {"time": None}),
            ("whiten", (), {"smooth_size": 2.0, "time": (1.0, 2.0, 20.0, 30.0)}),
            ("whiten", (2.0, 0.05), {"time": (5.0, 20.0)}),
        ],
    )
    def test_agrees(self, name, args, kwargs):
        pytest.importorskip("dascore")
        patch = noise()
        if "channel" in kwargs or args == ("channel",):
            time = {"time": (0, 40)}  # (as many channels)
            patch = patch.select(samples=True, **time).transpose()
            coords = {"channel": np.arange(40.0), "time": [0.0, 1.0]}
            patch = seis.Patch(patch.data, coords, ("channel", "time"))
        there = getattr(patch.to_dascore(), name)(*args, **kwargs)
        out = getattr(patch, name)(*args, **kwargs)
        close(out, there.data, rtol=1e-12)
        back = seis.Patch.from_dascore(there)
        assert out.coords.keys() == back.coords.keys()
        assert all(out.coords[c] == back.coords[c] for c in out.coords)
        assert out.attrs["history"] == back.attrs["history"]


class TestTraceNames:
    """`patch.tr` gives what ObsPy's method of the name gives."""

    @pytest.mark.parametrize(
        ("name", "args", "kwargs"),
        [
            ("filter", ("bandpass",), {"freqmin": 1.0, "freqmax": 10.0}),
            ("filter", ("lowpass",), {"freq": 10.0, "corners": 2}),
            ("filter", ("highpass",), {"freq": 1.0, "zerophase": False}),
            ("detrend", ("linear",), {}),
            ("detrend", ("constant",), {}),
            ("detrend", ("demean",), {}),
            ("normalize", (), {}),
            ("integrate", (), {}),
        ],
    )
    def test_agrees(self, name, args, kwargs):
        patch = noise()
        stream = patch.to_obspy()
        getattr(stream, name)(*args, **kwargs)
        out = getattr(patch.tr, name)(*args, **kwargs)
        close(out, np.stack([trace.data for trace in stream]))

    def test_rates_of_no_whole_nanosecond(self):
        """The step is the patch's own, not rounded to a nanosecond."""
        times = seis.get_coord(start=START, step=Fraction(1, 30), shape=2000)
        patch = seis.Patch(noise().data, {"time": times}, ("channel", "time"))
        expected = [trace.integrate().data for trace in patch.to_obspy()]
        close(patch.tr.integrate(), expected, 1e-13)
        band = {"freqmin": 1.0, "freqmax": 10.0}
        stream = patch.to_obspy().filter("bandpass", **band)
        close(patch.tr.filter("bandpass", **band), [trace.data for trace in stream])

    def test_numbers_as_documented(self):
        """Integers do not overflow, and float32 stays float32."""
        loud = seis.Patch(np.full(3, 20000, "i2"), {"time": [0.0, 1.0, 2.0]}, "time")
        np.testing.assert_array_equal(loud.tr.integrate().data, [0, 20000, 40000])
        low = np.array([-32768, 1, 2], "i2")
        low = seis.Patch(low, loud.coords, "time").tr.normalize()
        np.testing.assert_allclose(low.data, [-1, 1 / 32768, 2 / 32768])
        single = noise(dtype="f4")
        for out in (single.tr.filter("lowpass", freq=5.0), single.tr.normalize()):
            assert out.dtype == "f4"

    def test_sampling_rate(self):
        patch = noise()
        assert patch.tr.sampling_rate == patch.to_obspy()[0].stats.sampling_rate
        for time, rate in (
            (seis.get_coord(start=START, step=Fraction(1, 30), shape=2000), 30.0),
            (seis.get_coord(start=0.0, step=0.5, shape=2000), 2.0),
        ):
            other = seis.Patch(patch.data, {"time": time}, ("channel", "time"))
            assert other.tr.sampling_rate == rate
        for time, message in (
            (seis.get_coord(start=0.0, step=10.0, shape=3, units="ms"), "in ms, not"),
            ([0.0, 1.0, 3.0], "not evenly spaced"),
        ):
            other = seis.Patch(np.zeros(3), {"time": time}, "time")
            with pytest.raises(ValueError, match=f"^sampling_rate: .* {message}"):
                _ = other.tr.sampling_rate
        with pytest.raises(AttributeError, match=r"spool\[0\].tr.sampling_rate"):
            _ = seis.spool(patch).tr.sampling_rate

    def test_the_integral_goes_on_after_a_gap(self):
        """Where ObsPy's is missing to the end."""
        data = np.ones(1000)
        data[300:400] = np.nan
        time = seis.get_coord(start=START, step=0.01, shape=1000)
        patch = seis.Patch(data, {"time": time}, "time")
        out = patch.tr.integrate().data
        (trace,) = patch.to_obspy().integrate()
        np.testing.assert_allclose(out[:300], trace.data[:300])
        assert np.isnan(out[300:400]).all() and np.isnan(trace.data[300:]).all()
        np.testing.assert_allclose(out[[299, 400, 999]], [2.99, 2.99, 8.98])

    def test_limits_are_hertz(self):
        """In a patch whose times count milliseconds too."""
        patch = noise()
        band = {"freqmin": 1.0, "freqmax": 10.0}
        expected = patch.tr.filter("bandpass", **band).data
        times = seis.get_coord(start=0.0, step=10.0, shape=2000, units="ms")
        bare = seis.get_coord(start=0.0, step=0.01, shape=2000)
        for time in (times, bare):
            other = seis.Patch(patch.data, {"time": time}, ("channel", "time"))
            close(other.tr.filter("bandpass", **band), expected)

    def test_refusals(self):
        tr = noise().tr
        with pytest.raises(ValueError, match="'bandstop' is not one of bandpass"):
            tr.filter("bandstop", freqmin=1.0, freqmax=2.0)
        with pytest.raises(TypeError, match="'lowpass' takes freq"):
            tr.filter("lowpass", freqmax=2.0)
        with pytest.raises(ValueError, match="'simple' is not one of linear"):
            tr.detrend("simple")
        with pytest.raises(ValueError, match="filter bounds"):
            tr.filter("bandpass", freqmin=1.0, freqmax=60.0)
        for wrong in (np.nan, "10"):
            with pytest.raises(ValueError, match=f"freqmax: {wrong!r} is not a finite"):
                tr.filter("bandpass", freqmin=1.0, freqmax=wrong)
        with pytest.raises(ValueError, match=r"zerophase.*patch\.pass_filter"):
            tr.filter("lowpass", freq=2.0, zerophase=True)
        assert repr(tr).startswith("<seis.Patch") and repr(tr).endswith(".tr")


def louder(channel, factor, **changes):
    """A copy of a channel whose instrument is ``factor`` times as
    sensitive."""
    channel = copy.deepcopy(channel)
    channel.response.response_stages[0].stage_gain *= factor
    channel.response.instrument_sensitivity.value *= factor
    for name, value in changes.items():
        setattr(channel, name, value)
    return channel


class TestRemoveResponse:
    def test_states_its_pre_filt(self):
        """The band that is left goes with the samples."""
        patch, inventory = seis.Patch.from_obspy(obspy.read()), obspy.read_inventory()
        out = patch.remove_response(inventory, pre_filt=(0.05, 0.1, 30, 35))
        assert out.attrs["pre_filt"] == (0.05, 0.1, 30.0, 35.0)
        assert out.pass_filter(time=(1, 5)).attrs["pre_filt"] == out.attrs["pre_filt"]
        assert "pre_filt" not in patch.remove_response(inventory).attrs

    @pytest.mark.parametrize("output", ["VEL", "DISP", "ACC", "DEF", "vel"])
    def test_is_obspys(self, output):
        stream, inventory = obspy.read(), obspy.read_inventory()
        patch = seis.Patch.from_obspy(stream)
        options = {"pre_filt": (0.05, 0.1, 30, 35), "water_level": 40}
        out = patch.remove_response(inventory, output, **options)
        expected = stream.remove_response(inventory, output, **options)
        close(out, [tr.data for tr in expected])
        units = {"VEL": "m/s", "DISP": "m", "ACC": "m/s^2", "DEF": None}
        units = units[output.upper()]
        if units is None:
            assert not out.attrs["data_units"] and not out.attrs["data_type"]
        else:
            assert out == out.update_attrs(data_units=units)
            assert out.attrs["data_type"]
        (history,) = out.attrs["history"]
        assert f"output='{output}',pre_filt='(0.05, 0.1, 30, 35)'" in history
        assert out.coords["time"] == patch.coords["time"]
        assert out.get_array("station").tolist() == ["RJOB"] * 3

    def test_any_layout(self):
        patch, inventory = seis.Patch.from_obspy(obspy.read()), obspy.read_inventory()
        out = patch.remove_response(inventory)
        turned = patch.transpose().remove_response(inventory)
        assert turned.dims == ("time", "seed_id")
        np.testing.assert_array_equal(turned.data.T, out.data)
        one = seis.Patch(
            patch.data[1],
            {"time": patch.get_coord("time")},
            "time",
            {"network": "BW", "station": "RJOB", "channel": "EHN"},
        )
        one = one.remove_response(inventory)
        assert one.dims == ("time",)
        np.testing.assert_array_equal(one.data, out.data[1])

    def test_codes_are_found_as_functions_find_them(self):
        """In `channel` where it holds text, and in a label of no dimension."""
        patch, inventory = seis.Patch.from_obspy(obspy.read()), obspy.read_inventory()
        codes = {"channel": ["EHZ", "EHN", "EHE"], "station": ((), np.array(["RJOB"]))}
        coords = {"time": patch.get_coord("time"), **codes}
        dims = ("channel", "time")
        other = seis.Patch(patch.data, coords, dims, {"network": "BW"})
        np.testing.assert_array_equal(
            other.remove_response(inventory).data, patch.remove_response(inventory).data
        )

    @pytest.mark.filterwarnings("ignore:.*sensitivities differ")
    def test_options(self):
        patch, inventory = seis.Patch.from_obspy(obspy.read()), obspy.read_inventory()
        for options, units in (
            ({"zero_mean": False, "taper": False}, "m/s"),
            ({"taper_fraction": 0.2, "water_level": None}, "m/s"),
            # (counts are left in the result)
            ({"end_stage": 1}, ""),
        ):
            out = patch.remove_response(inventory, **options)
            expected = obspy.read().remove_response(inventory, **options)
            close(out, [tr.data for tr in expected])
            assert out.attrs["data_units"] == units
            assert out.attrs["data_type"] == ("velocity" if units else "")

    def test_the_caller_is_warned(self):
        patch, inventory = seis.Patch.from_obspy(obspy.read()), obspy.read_inventory()
        with pytest.warns(sw.ResponseWarning, match="differ") as caught:
            patch.remove_response(inventory, end_stage=1)
        assert caught[0].filename == __file__

    def test_each_channel_has_its_own_response(self):
        """The same samples under responses of other codes and epochs."""
        inventory = obspy.read_inventory().select(network="BW", station="RJOB")
        (*_, vertical), turn = verticals(inventory), obspy.UTCDateTime(2020, 1, 1)
        (network,) = inventory
        del network.stations[1:]
        network.stations[0].end_date = None
        network.stations[0].channels = [
            louder(vertical, 1, start_date=turn, end_date=None),
            louder(vertical, 2, start_date=None, end_date=turn),
            louder(vertical, 4, start_date=None, end_date=None, code="EHN"),
            louder(vertical, 8, start_date=None, end_date=None, location_code="10"),
        ]
        codes = {
            "network": ("channel", ["BW"] * 3),
            "station": ("channel", ["RJOB"] * 3),
            "location": ("channel", ["10", "", ""]),
            "channel": ("channel", ["EHZ", "EHN", "EHZ"]),
        }
        row = noise().data[0]
        for year, last in (("2019", 2), ("2021", 1)):
            time = seis.get_coord(start=f"{year}-06-01", step=0.01, shape=len(row))
            patch = seis.Patch(
                np.stack([row] * 3), codes | {"time": time}, ("channel", "time")
            )
            out = patch.remove_response(inventory).data
            assert np.abs(out[0]).max() > 0
            np.testing.assert_allclose(out[0] * 8, out[1] * 4, rtol=1e-9)
            np.testing.assert_allclose(out[0] * 8, out[2] * last, rtol=1e-9)

    @pytest.mark.parametrize(
        ("units", "metres"),
        [
            ("M/S", 1.0),
            ("m/s", 1.0),
            ("NM/S", 1e-9),
            ("CM/SEC", 1e-2),
            ("M/S**2", None),
            ("M/(S**2)", None),
            ("NM/S**2", None),
            ("NM/(S**2)", None),
            ("CM/SEC**2", None),
        ],
    )
    def test_units_of_ground_motion(self, units, metres):
        """The label holds for the samples: a response per nanometre is one
        per metre times 1e9."""
        patch = seis.Patch.from_obspy(obspy.read()[:1])
        inventory = obspy.read_inventory()
        known = patch.remove_response(inventory).data
        for channel in verticals(inventory):
            channel.response.response_stages[0].input_units = units
        out = patch.remove_response(inventory)
        assert out == out.update_attrs(data_units="m/s", data_type="velocity")
        if metres:
            np.testing.assert_allclose(out.data, known * metres, rtol=1e-9)

    @pytest.mark.parametrize("units", ["PA", "M/M", "C"])
    def test_units_of_other_sensors(self, units):
        """The units of what is not ground motion are not named."""
        inventory = obspy.read_inventory()
        for channel in verticals(inventory):
            stages = channel.response.response_stages
            stages[0].input_units = units
            # (stored in any order: the first is the one numbered so)
            stages[0], stages[1] = stages[1], stages[0]
            stages[0].input_units = "M/S"
        patch = seis.Patch.from_obspy(obspy.read())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sw.ResponseWarning)
            out = patch.remove_response(inventory)
        assert not out.attrs["data_units"] and not out.attrs["data_type"]

    def test_a_polynomial_response(self):
        """Of the samples, in float64 too."""
        inventory = obspy.read_inventory()
        for channel in verticals(inventory):
            stage = PolynomialResponseStage(
                *(1, None, None, "M/S", "V", 0.0, 100.0, 0.0, 1.0, 0.0, [1.0, 2.0])
            )
            channel.response = Response(response_stages=[stage])
        trace = obspy.read()[0]
        trace.data = trace.data.astype("f4")
        out = seis.Patch.from_obspy(trace).remove_response(inventory)
        assert out.dtype == "f8" and not out.attrs["data_units"]
        expected = 1.0 + 2.0 * trace.data.astype("f8")
        np.testing.assert_allclose(out.data[0], expected, rtol=1e-12)

    def test_refusals(self):
        patch, inventory = seis.Patch.from_obspy(obspy.read()), obspy.read_inventory()
        with pytest.raises(ValueError, match=r"no response in.*IU\.ANMO\.00\.BHZ"):
            make_patch().remove_response(inventory)
        with pytest.raises(ValueError, match="output"):
            patch.remove_response(inventory, "JERK")
        with pytest.raises(ValueError, match="no samples"):
            patch.select(time=(0, 0), samples=True).remove_response(inventory)
        with pytest.raises(ValueError, match="dimensions"):
            seis.Patch(np.zeros((2, 2)), {}, ("x", "y")).remove_response(inventory)
        for wrong in (None, "inventory.xml", 3):
            with pytest.raises(TypeError, match="inventory"):
                patch.remove_response(wrong)
        with pytest.raises(TypeError, match="water_level"):
            patch.remove_response(inventory, water_level="60")
        with pytest.raises(TypeError, match="unexpected keyword"):
            patch.remove_response(inventory, waterlevel=60)
        for name in ("zero_mean", "taper"):
            with pytest.raises(TypeError, match=f"{name}: 'False' is neither"):
                patch.remove_response(inventory, **{name: "False"})
        for wrong in (1.0, (1.0, 2.0), "abcd"):
            with pytest.raises(ValueError, match="pre_filt"):
                patch.remove_response(inventory, pre_filt=wrong)
