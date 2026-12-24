"""Patches and spools to and from ObsPy, xarray and DASCore."""

from __future__ import annotations

import sys
from fractions import Fraction

import numpy as np
import obspy
import pytest
import xarray as xr
from patch_helpers import START, make_patch, numbered

import seis
from seis.warnings import MissingWaveformWarning


class TestTimeseries:
    IDS = ("IU.ANMO.00.BHZ", "IU.COLA..BHN")

    def make(self, data=None, **kwargs) -> seis.Patch:
        data = np.arange(20.0).reshape(2, 10) if data is None else data
        kwargs = {"start": "2024-01-01", "step": 0.01} | kwargs
        return seis.Patch.from_timeseries(data, **kwargs)

    @pytest.mark.parametrize(
        "start", ["1970-01-01T00:00:05", 5, 5.0, np.int64(5), obspy.UTCDateTime(5)]
    )
    def test_start_is_any_time(self, start):
        """Seconds since 1970 too, as `select` takes them."""
        patch = self.make(start=start)
        assert patch.get_coord("time").min() == np.datetime64("1970-01-01T00:00:05")
        assert patch.select(time=(5, 5.05)).shape == (2, 6)

    @pytest.mark.parametrize("start", [1700000000.01, np.float64(1e9 + 0.07), 0.1])
    def test_a_start_is_read_as_select_reads_it(self, start):
        """As the decimal it is written as, so the first sample is kept."""
        patch = self.make(start=start)
        first = np.datetime64(int(start), "s") + np.timedelta64(
            round(start % 1 * 100) * 10, "ms"
        )
        assert patch.get_coord("time").min() == first
        assert patch.select(time=(start, None)).shape == patch.shape
        months = self.make(start=np.datetime64("2020-03"))
        assert months.get_coord("time").min() == np.datetime64("2020-03-01")

    def test_ids_of_codes_with_a_dot(self):
        """The label of a channel gives back its codes."""
        stats = {"network": "XX", "station": "A.B%2E", "channel": "HHZ"}
        patch = seis.Patch.from_obspy(obspy.Trace(np.arange(8.0), stats))
        ids = patch.get_array("seed_id").to_pylist()
        again = seis.Patch.from_timeseries(
            patch.data, start="2024-01-01", step=1.0, channel=ids
        )
        assert ids == ["XX.A%2EB%252E..HHZ"]
        assert again.get_array("seed_id").to_pylist() == ids
        assert again.get_array("station").to_pylist() == ["A.B%2E"]

    @pytest.mark.parametrize(
        ("name", "codes"),
        [
            ("XX.A%2EB.0.0.HHZ", ("XX", "A.B", "0.0", "HHZ")),
            ("XX.50%25..HZ", ("XX", "50%", "", "HZ")),
            ("XX.A.0%25.HHZ", ("XX", "A", "0%25", "HHZ")),  # (as the reader's label)
            ("...", ("", "", "", "")),
        ],
    )
    def test_ids_of_rare_codes(self, name, codes):
        """Read back as they are written: the location keeps its dots."""
        patch = self.make(channel=["IU.ANMO.00.BHZ", name])
        assert patch.get_array("seed_id").to_pylist() == ["IU.ANMO.00.BHZ", name]
        names = ("network", "station", "location", "channel")
        assert tuple(patch.get_array(n).to_pylist()[1] for n in names) == codes

    def test_ids_make_the_patch_of_a_file(self):
        """The one of ObsPy's traces, which is the reader's."""
        data = np.arange(20, dtype="i4").reshape(2, 10)
        header = {"sampling_rate": 100.0, "starttime": obspy.UTCDateTime(2024, 1, 1)}
        stream = obspy.Stream(obspy.Trace(row, header) for row in data)
        for trace, name in zip(stream, self.IDS, strict=True):
            trace.id = name
        patch = self.make(data, channel=self.IDS)
        there = seis.Patch.from_obspy(stream)
        assert patch == there and patch.attrs == there.attrs
        assert dict(patch.coords) == dict(there.coords)
        one = self.make(data[0], channel=self.IDS[0], units="m/s")
        assert one.shape == (1, 10) and one.attrs["data_units"] == "m/s"
        assert one.to_obspy()[0].id == self.IDS[0]

    def test_other_names_label_the_channels(self):
        assert self.make().get_array("channel").tolist() == [0, 1]
        patch = self.make(channel=["BHZ", "IU.ANMO.00.BHZ"])  # (not all are ids)
        assert patch.get_array("channel").to_pylist() == ["BHZ", "IU.ANMO.00.BHZ"]
        assert set(patch.coords) == {"channel", "time"}
        assert self.make(channel=[7, 9]).get_array("channel").tolist() == [7, 9]

    def test_coordinates_along_the_channels(self):
        patch = self.make(
            coords={
                "network": "XX",
                "station": ["A", "B"],
                "depth": [10.0, 250.0],
                "location": None,  # (not given)
            }
        )
        assert set(patch.coords) == {"channel", "time", "network", "station", "depth"}
        assert patch.dims == ("channel", "time")
        assert patch.get_array("network").to_pylist() == ["XX", "XX"]
        assert patch.select(station="B").get_array("depth").tolist() == [250.0]
        # a label of another patch stands for all
        other = self.make(coords={"station": patch.get_array("station")[0]})
        assert other.get_array("station").to_pylist() == ["A", "A"]

    def test_distance(self):
        """In metres; the dimension where it alone tells the channels apart."""
        patch = self.make(distance=[0, 5], coords={"station": "A"})
        assert patch.dims == ("distance", "time")
        assert patch.get_coord("distance").units == "m"
        assert patch.coords.dim_map["station"] == ("distance",)
        coord = seis.get_coord([0.0, 1.0], units="km")
        patch = self.make(distance=coord, channel=self.IDS)
        assert patch.dims == ("seed_id", "time")
        assert patch.get_coord("distance").units == "km"
        assert self.make(distance=3.0).dims == ("channel", "time")
        coord = seis.get_coord(start=0, step=Fraction(3, 2), shape=2)
        patch = self.make(distance=coord)
        assert patch.get_coord("distance").step_exact == Fraction(3, 2)
        coord = xr.DataArray([0.0, 1.0], attrs={"units": "km"})
        assert self.make(distance=coord).get_coord("distance").units == "km"

    @pytest.mark.parametrize("step", [Fraction(1, 3), np.timedelta64(10, "ms"), 2])
    @pytest.mark.parametrize("count", [0, 1, 4])
    def test_times(self, step, count):
        patch = self.make(np.ones((1, count)), start=START, step=step)
        seconds = step / np.timedelta64(1, "s") if hasattr(step, "dtype") else step
        assert patch.get_coord("time").step_exact == Fraction(
            seconds
        ).limit_denominator(100)
        assert patch.get_array("time").dtype == "M8[ns]"

    def test_samples_are_viewed(self):
        data = np.zeros((2, 5))
        assert np.shares_memory(self.make(data).data, data)
        assert np.shares_memory(self.make(data[0]).data, data)

    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"data": np.zeros((1, 2, 3))}, ValueError, "data: 3 dimensions"),
            ({"data": 1.0}, ValueError, "data: 0 dimensions"),
            ({"data": np.ma.masked_all((1, 3))}, ValueError, "masked"),
            ({"data": [np.zeros(3), np.ma.masked_all(3)]}, ValueError, "masked"),
            ({"channel": [["A"], ["B"]]}, ValueError, "text labels lie along one"),
            ({"channel": [b"IU.A..BHZ", b"IU.B..BHZ"]}, ValueError, "channel|dtype"),
            ({"start": None}, ValueError, "start: None is not a time"),
            ({"start": np.nan}, ValueError, "start: nan is not a time"),
            ({"start": 1e12}, ValueError, "start: 1000000000000.0 is not a time"),
            ({"start": True}, ValueError, "start: True is neither a number nor a time"),
            ({"step": 0}, ValueError, "step: 0 is not above 0"),
            ({"step": -1.0}, ValueError, "step: -1.0 is not above 0"),
            ({"channel": [1, 2, 3]}, ValueError, r"channel: labels .* 2 rows"),
            ({"channel": "IU.ANMO.00.BHZ"}, ValueError, "channel: labels"),
            (
                {"coords": {"station": ["A"]}},
                ValueError,
                "station: labels .* time runs along it",
            ),
            (
                {"channel": IDS, "coords": {"station": "A"}},
                ValueError,
                "station: the ids",
            ),
            ({"coords": {"time": [1, 2]}}, ValueError, "coords: the times are those"),
            ({"coords": {"distance": 1}}, ValueError, "distance is an argument"),
            ({"data_units": "mm/s"}, TypeError, "data_units"),
        ],
    )
    def test_wrong_use(self, kwargs, error, match):
        with pytest.raises(error, match=match):
            self.make(**kwargs)


class TestObsPy:
    def test_round_trip_of_a_stream(self):
        stream = obspy.read()
        spool = seis.Spool.from_obspy(stream)
        assert [p.dims for p in spool] == [("seed_id", "time")] * 3
        for a, b in zip(spool.to_obspy(), stream, strict=True):
            assert type(a) is obspy.Trace
            assert a.id == b.id and a.stats.starttime.ns == b.stats.starttime.ns
            assert a.stats.delta == b.stats.delta
            np.testing.assert_array_equal(a.data, b.data)
        before = spool[0].data.copy()
        spool[0].to_obspy()[0].data[:] = -1  # the trace's own samples
        np.testing.assert_array_equal(spool[0].data, before)

    @pytest.mark.parametrize("make", [seis.spool, seis.Spool.from_obspy])
    def test_gaps_divide_a_trace(self, make):
        stream = obspy.read()[:2]
        whole = stream[0].data.copy()
        data = np.ma.masked_array(whole, np.zeros(len(whole), bool))
        data.mask[100:200] = True
        stream[0].data = data
        stats = stream[0].stats.copy()
        spool = make(stream)
        assert [patch.shape[1] for patch in spool] == [100, 2800, 3000]
        np.testing.assert_array_equal(spool[1].data[0], whole[200:])
        first, second = (patch.get_array("time")[0] for patch in spool[:2])
        assert second - first == np.timedelta64(2, "s")
        # (splitting a trace writes to its header in ObsPy)
        assert stream[0].stats == stats and np.ma.isMaskedArray(stream[0].data)
        assert [patch.shape for patch in make(stream[0])] == [(1, 100), (1, 2800)]
        data.mask[:] = True
        assert len(make(stream[0])) == 0

    def test_parts_keep_the_times_of_their_trace(self):
        """At a rate whose interval is no whole number of nanoseconds too."""
        data = np.arange(1000)
        trace = obspy.Trace(data, {"sampling_rate": 3})
        times = seis.Patch.from_obspy(trace).get_array("time")
        trace.data = np.ma.masked_array(data, data % 100 == 1)
        parts = [patch.get_array("time") for patch in seis.spool(trace)]
        assert len(parts) == 11
        np.testing.assert_array_equal(np.concatenate(parts), times[data % 100 != 1])

    def test_log_channels_are_left_out(self):
        """With one warning for the call, of streams in a list too."""
        text = obspy.Trace(np.frombuffer(b"clock set", "S1"), {"channel": "LOG"})
        still = obspy.Trace(np.ones(9), {"channel": "ACE", "sampling_rate": 0.0})
        stream = obspy.Stream([text, obspy.read()[0], still])
        for make, given in (
            (seis.Spool.from_obspy, stream),
            (seis.spool, stream),
            (seis.spool, [stream, stream[:1]]),
        ):
            with pytest.warns(MissingWaveformWarning) as caught:
                assert [patch.shape for patch in make(given)] == [(1, 3000)]
            assert len(caught) == 1 and caught[0].filename == __file__
            message = str(caught[0].message)
            assert message.startswith("2 channel(s) left out: text, or a sampling rate")
            assert message.endswith("have: ...LOG, ...ACE")

    def test_a_trace_that_cannot_be_taken_is_named(self):
        stream = obspy.read()
        stream[1].stats.sampling_rate = -1
        match = r"^from_obspy: BW\.RJOB\.\.EHN: .*sampling rate of -1"
        with pytest.raises(ValueError, match=match):
            seis.Spool.from_obspy(stream)

    def test_aligned_traces_make_one_patch(self):
        stream = obspy.read()
        patch = seis.Patch.from_obspy(stream)
        assert patch.shape == (3, 3000)
        assert patch.get_array("channel").to_pylist() == ["EHZ", "EHN", "EHE"]
        assert patch.get_array("source_id")[0].as_py() == "FDSN:BW_RJOB__E_H_Z"
        ids = patch.get_array("seed_id").to_pylist()
        assert ids == [trace.id for trace in stream]
        assert patch.get_coord("time").step_exact == Fraction(1, 100)
        assert seis.Patch.from_obspy(patch.to_obspy()) == patch

    def test_samples_are_copied_unless_read_only(self):
        trace = obspy.read()[0]
        patch = seis.Patch.from_obspy(trace)
        assert not np.shares_memory(patch.data, trace.data)
        trace.data.flags.writeable = False
        assert np.shares_memory(seis.Patch.from_obspy(trace).data, trace.data)

    @pytest.mark.parametrize(
        "rate", [1 / 3, 3, 7, 30, 99.98, 120, 512, 2000.1234, 2499.99, 44100]
    )
    def test_times_are_obspys(self, rate):
        start = obspy.UTCDateTime(ns=int(START.astype("i8")) + 123_456_789)
        trace = obspy.Trace(np.arange(5000), {"sampling_rate": rate})
        trace.stats.starttime = start
        patch = seis.Patch.from_obspy(trace)
        for k in (0, 1, 2, 3, 10, 1001, 4999):
            time = start + k * trace.stats.delta
            assert patch.get_array("time")[k].astype("i8") == time.ns
            assert patch.select(time=(time, None)).data[0, 0] == k
            assert patch.select(time=(None, time)).data[0, -1] == k
        (back,) = patch.to_obspy()
        assert back.stats.sampling_rate == trace.stats.sampling_rate
        assert back.stats.endtime.ns == trace.stats.endtime.ns

    def test_a_long_trace_of_an_odd_rate(self):
        """Its step is held to below a nanosecond over the whole trace."""
        data = np.broadcast_to(np.zeros(1, "i1"), 3 * 10**9)
        trace = obspy.Trace(header={"sampling_rate": 99.98765432101234})
        object.__setattr__(trace, "data", data)
        trace.stats.__dict__["npts"] = len(data)
        coord = seis.Patch.from_obspy(trace).get_coord("time")
        end = (len(data) - 1) / Fraction(trace.stats.sampling_rate) * 10**9
        assert abs(coord.max().astype("i8") - end) < 2

    @pytest.mark.parametrize("rate", [0.0015904259448963074, 1 / 3600, 1e-9])
    def test_a_spool_holds_any_rate(self, rate):
        trace = obspy.Trace(np.zeros(5), {"sampling_rate": rate})
        (patch,) = seis.spool(trace)
        (back,) = patch.to_obspy()
        assert back.stats.sampling_rate == pytest.approx(rate, rel=1e-14)
        assert abs(back.stats.endtime.ns - trace.stats.endtime.ns) < 2

    def test_times_of_files_agree(self, tmp_path):
        header = {"network": "IU", "station": "ANMO", "sampling_rate": 30}
        trace = obspy.Trace(np.arange(100, dtype="i4"), header)
        trace.write(tmp_path / "a.mseed", "MSEED")
        (read,) = seis.spool(tmp_path / "a.mseed")
        patch = seis.Patch.from_obspy(trace)
        apart = patch.get_array("time") - read.get_array("time")
        assert set(apart.astype("i8")) == {0, 1}  # rounded, and rounded down

    def test_other_channel_codes(self):
        """They have no source id, which would not tell them."""
        for channel in ("XY12", "HZ", "Z", ""):
            trace = obspy.Trace(np.zeros(3), {"channel": channel, "station": "A"})
            patch = seis.Patch.from_obspy(trace)
            assert "source_id" not in patch.coords
            assert patch.to_obspy()[0].id == trace.id

    def test_empty_trace(self):
        patch = seis.Patch.from_obspy(obspy.Trace(header={"sampling_rate": 40}))
        assert patch.shape == (1, 0)
        (trace,) = patch.to_obspy()
        assert len(trace) == 0 and trace.stats.sampling_rate == 40

    def test_one_dimension_takes_its_codes_from_the_attrs(self):
        time = seis.get_coord(start=START, step=0.5, shape=4)
        attrs = {"network": "IU", "station": "ANMO", "channel": "BHZ"}
        patch = seis.Patch(np.arange(4.0), {"time": time}, "time", attrs)
        (trace,) = patch.to_obspy()
        assert trace.id == "IU.ANMO..BHZ" and trace.stats.sampling_rate == 2.0

    def test_das_channels_keep_their_distance(self):
        coords = {
            "time": seis.get_coord(start=START, step=0.5, shape=4),
            "distance": [10.0, 20.0],
        }
        patch = seis.Patch(np.arange(8.0).reshape(4, 2), coords, ("time", "distance"))
        stream = patch.to_obspy()
        assert [tr.stats.distance for tr in stream] == [10.0, 20.0]
        assert stream[1].data.tolist() == [1, 3, 5, 7]

    @pytest.mark.parametrize("units, metres", [("m", 2.0), ("km", 2000.0)])
    def test_distances_are_in_metres(self, units, metres):
        coords = {
            "distance": seis.get_coord([2.0], units=units),
            "time": seis.get_coord(start=START, step=0.5, shape=4),
        }
        patch = seis.Patch(np.zeros((1, 4)), coords, ("distance", "time"))
        assert patch.to_obspy()[0].stats.distance == metres

    def test_distances_of_no_length(self):
        coords = {
            "distance": seis.get_coord([2.0], units="degrees"),
            "time": seis.get_coord(start=START, step=0.5, shape=4),
        }
        patch = seis.Patch(np.zeros((1, 4)), coords, ("distance", "time"))
        with pytest.raises(ValueError, match="degrees, no length"):
            patch.to_obspy()

    def test_refusals(self):
        with pytest.raises(ValueError, match="at most one other"):
            seis.Patch(np.zeros((2, 2)), {}, ("x", "y")).to_obspy()
        with pytest.raises(ValueError, match="numbers, not dates"):
            seis.Patch(np.zeros(3), {"time": [0, 1, 2]}, "time").to_obspy()
        uneven = START + np.array([0, 1, 5], "m8[s]")
        with pytest.raises(ValueError, match="not evenly sampled"):
            seis.Patch(np.zeros(3), {"time": uneven}, "time").to_obspy()
        time = seis.get_coord(start=START, step=-0.5, shape=4)
        patch = seis.Patch(np.zeros(4), {"time": time}, "time")
        with pytest.raises(ValueError, match="decrease"):
            patch.to_obspy()
        with pytest.raises(ValueError, match="0 samples along time"):
            patch.select(time=(0, 1)).to_obspy()
        stream = obspy.read()
        start = stream[0].stats.starttime
        stream[1].stats.starttime = obspy.UTCDateTime(ns=start.ns + 400)
        assert stream[1].stats.starttime == start  # to ObsPy, not to seis
        with pytest.raises(ValueError, match="differ in starttime"):
            seis.Patch.from_obspy(stream)
        with pytest.raises(ValueError, match="is empty"):
            seis.Patch.from_obspy(obspy.Stream())
        stream = obspy.read()
        stream[0].data = stream[0].data.astype("f4")
        with pytest.raises(ValueError, match="differ in dtype"):
            seis.Patch.from_obspy(stream)
        stream = obspy.read()
        stream[0].data = np.ma.masked_less(stream[0].data, 0)
        for masked in (stream, stream[0]):
            with pytest.raises(ValueError, match="masked"):
                seis.Patch.from_obspy(masked)
        stream[1].stats.sampling_rate = 0
        with pytest.raises(ValueError, match="sampling rate of 0"):
            seis.Patch.from_obspy(stream[1])


class TestXarray:
    def test_round_trip(self):
        patch = make_patch(data_units="m/s", gain=None).transpose()
        array = patch.to_xarray()
        assert array.dims == ("time", "seed_id")
        assert np.shares_memory(array.values, patch.data)
        assert array.attrs["units"] == "m/s"
        assert "gain" not in array.attrs and "data_units" not in array.attrs
        assert array.station.values.tolist() == ["ANMO", "COLA"]
        back = seis.Patch.from_xarray(array)
        assert back == patch
        assert back.attrs["data_units"] == "m/s" and "units" not in back.attrs

    def test_units_and_dimensions_without_labels(self):
        coords = {"x": seis.get_coord([0.0, 5.0], units="m")}
        patch = seis.Patch(np.zeros((2, 3)), coords, ("x", "k"))
        array = patch.to_xarray()
        assert array.x.attrs == {"units": "m"} and "k" not in array.coords
        assert seis.Patch.from_xarray(array) == patch

    def test_a_number_that_labels_the_whole_patch(self):
        array = make_patch().to_xarray().assign_coords(depth=8000.0)
        there = seis.Patch.from_xarray(array).to_xarray()
        assert there.depth.item() == 8000.0 and there.depth.dims == ()

    def test_units_changed_in_xarray(self):
        array = make_patch(data_units="m/s").to_xarray()
        scaled = (array * 1000).assign_attrs(units="mm/s")
        assert seis.Patch.from_xarray(scaled).attrs["data_units"] == "mm/s"

    def test_one_channel_of_an_array(self):
        array = seis.Patch.from_obspy(obspy.read()).to_xarray()
        patch = seis.Patch.from_xarray(array.isel(seed_id=1))
        assert patch.dims == ("time",) and patch.attrs["station"] == "RJOB"
        (trace,) = patch.to_obspy()
        assert trace.id == "BW.RJOB..EHN"
        np.testing.assert_array_equal(trace.data, obspy.read()[1].data)

    def test_another_library_cannot_reshape_the_patch(self):
        patch = make_patch()
        patch.to_xarray().data.resize((20, 10), refcheck=False)
        patch.get_array("time").resize((50, 2), refcheck=False)
        assert patch.data.shape == (2, 100) and patch.get_array("time").ndim == 1

    def test_samples_are_copied(self):
        array = xr.DataArray(np.zeros(4), dims="time")
        patch = seis.Patch.from_xarray(array)
        array[0] = 5
        assert patch.data[0] == 0


@pytest.mark.parametrize("package", ["obspy", "dascore"])
def test_missing_packages(package, monkeypatch):
    patch = make_patch()
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ImportError, match="pip install"):
        getattr(patch, f"to_{package}")()


@pytest.fixture(scope="module")
def dascore():
    return pytest.importorskip("dascore")


@pytest.mark.usefixtures("dascore")
class TestDascore:
    """Where DASCore is installed (``--group dascore``)."""

    def patches(self):
        third = seis.get_coord(start=START, step=Fraction(1, 3), shape=10)
        return [
            make_patch(data_units="m/s", gain=2.5),
            make_patch(step=0.5, n=1),
            seis.Patch(np.arange(10), {"time": third}, "time"),
            # grids whose first label lies between nanoseconds
            seis.Patch(np.arange(10), {"time": third}, "time").select(
                time=(1, 9), samples=True
            ),
            seis.Patch.from_obspy(obspy.Trace(np.arange(9), {"sampling_rate": 7})),
            seis.Patch(np.arange(6), {}, "time").select(time=(1, 4), samples=True),
            seis.Patch(
                np.zeros((2, 3), "f4"),
                {
                    "distance": seis.get_coord([0.0, 7.0], units="m"),
                    "time": ("time", [0.0, 1.0, 5.0]),
                    "gauge": (None, 10.0),
                },
                ("distance", "time"),
            ),
        ]

    def test_round_trips(self, dascore):
        for patch in self.patches():
            there = patch.to_dascore()
            assert isinstance(there, dascore.Patch)
            assert np.shares_memory(there.data, patch.data)
            back = seis.Patch.from_dascore(there)
            assert back == patch
            assert list(back.coords) == list(patch.coords)
            for name, coord in patch.coords.items():
                assert back.coords[name].step_exact == coord.step_exact
                assert there.coords.coord_map[name].step_exact == coord.step_exact
                assert back.coords[name]._raw.grid == coord._raw.grid
                assert back.coords[name].units == coord.units
            assert there == back.to_dascore()

    def test_example_patches(self, dascore):
        for name in ("random_das", "wacky_dim_coords_patch"):
            there = dascore.get_example_patch(name)
            patch = seis.Patch.from_dascore(there)
            assert patch.to_dascore() == there
            assert patch.dims == there.dims
            np.testing.assert_array_equal(
                patch.get_array("time"), there.get_array("time")
            )

    def test_the_same_selections(self, dascore):
        patch = numbered(make_patch(stations=("ANMO", "COLA", "ANTO")))
        there = patch.to_dascore()
        for query in (
            {"time": (START + np.timedelta64(101, "ms"), None)},
            {"time": ("2024-01-01T00:00:00.3", "2024-01-01T00:00:00.2")},
            {"channel": (1, 2)},
            {"station": "AN*"},
            {"station": ["COLA"]},
            {"time": (5, -5), "samples": True},
            {"channel": -1, "samples": True},
        ):
            assert patch.select(**query).to_dascore() == there.select(**query), query
        assert patch.transpose().to_dascore() == there.transpose()

    def test_the_same_equality(self):
        patch = make_patch()
        for other in (
            make_patch(gain=3),
            make_patch(tag="x"),
            make_patch(data_units="m"),
            make_patch(step=0.02),
        ):
            same = patch.to_dascore() == other.to_dascore()
            assert (patch == other) is bool(same)

    def test_a_correlation_in_a_file(self, dascore, tmp_path):
        """As the guide on patches saves it."""
        patch = make_patch()
        pairs = patch.correlate(seed_id=patch.get_array("seed_id")[0])
        pairs.to_dascore().io.write(tmp_path / "pairs.h5", "dasdae")
        assert seis.spool(dascore.spool(tmp_path / "pairs.h5"))[0] == pairs

    def test_spools(self, dascore):
        patches = [make_patch(), make_patch(start=START + np.timedelta64(1, "s"))]
        there = dascore.spool([p.to_dascore() for p in patches])
        spool = seis.spool(there)
        assert list(spool) == patches
        assert len(seis.spool(there[0])) == 1
        back = spool.to_dascore()
        assert isinstance(back, dascore.BaseSpool) and len(back) == 2
        (joined,) = spool.chunk(time=None)
        assert joined.to_dascore() == there.chunk(time=None)[0]
