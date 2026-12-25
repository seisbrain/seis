"""`seis.Patch` and its coordinates."""

from __future__ import annotations

import copy
import datetime
import os
import pickle
import subprocess
import sys
import types
from fractions import Fraction

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from obspy import Stream, Trace, UTCDateTime
from patch_helpers import START, make_patch, numbered

import seis


def ns(seconds):
    return START + np.timedelta64(round(seconds * 1e9), "ns")


class TestData:
    def test_the_callers_array_is_viewed_and_left_alone(self):
        data = np.zeros((3, 50))
        patch = seis.Patch(data, {}, ("x", "time"))
        assert np.shares_memory(patch.data, data)
        assert data.flags.writeable
        data[1, 2] = 5.0  # documented: the patch sees it
        assert patch.data[1, 2] == 5.0

    def test_data_is_read_only_and_one_object(self):
        patch = make_patch()
        data = patch.data
        assert np.shares_memory(data, patch.data)
        assert not data.flags.writeable
        assert not data.flags.owndata and data.base is not None
        with pytest.raises(ValueError, match="WRITEABLE"):
            data.flags.writeable = True
        with pytest.raises(AttributeError):
            patch.data = np.zeros(3)
        with pytest.raises(AttributeError):
            patch.other = 1

    def test_data_outlive_the_patch(self):
        data = seis.Patch(np.arange(1000.0), {}, "time").data
        kept = [np.full(1000, k) for k in range(20)]
        assert data.sum() == 499500 and len(kept) == 20

    @pytest.mark.parametrize(
        "view",
        [
            lambda x: x[::2, 1:],
            lambda x: x[::-1],
            lambda x: x[:, ::-3],
            lambda x: x.T,
            lambda x: np.broadcast_to(x[0], (4, 30)),
            lambda x: x[:0],
            lambda x: np.asfortranarray(x),
        ],
    )
    def test_any_strides(self, view):
        data = view(np.arange(600.0).reshape(20, 30))
        patch = seis.Patch(data, {}, ("a", "b"))
        np.testing.assert_array_equal(patch.data, data)
        assert patch.shape == data.shape
        assert data.size == 0 or np.shares_memory(patch.data, data)

    @pytest.mark.parametrize(
        "dtype", ["f4", "f8", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8"]
    )
    def test_dtypes(self, dtype):
        patch = seis.Patch(np.ones(4, dtype), {}, ("time",))
        assert patch.dtype == np.dtype(dtype) == patch.data.dtype

    @pytest.mark.parametrize("dtype", [">c8", "f2", ">f4", "?", "U3", "M8[ns]", "O"])
    def test_other_dtypes_are_refused(self, dtype):
        with pytest.raises(ValueError, match="is not supported"):
            seis.Patch(np.zeros(4, dtype), {}, ("time",))

    def test_unaligned_data_are_refused(self):
        data = np.zeros(5, [("a", "i1"), ("b", "f4")])["b"]
        with pytest.raises(ValueError, match="not aligned"):
            seis.Patch(data, {}, ("time",))

    def test_masked_data_are_refused(self):
        with pytest.raises(ValueError, match="masked"):
            seis.Patch(np.ma.masked_less([1.0, 2.0], 1.5), {}, ("time",))
        with pytest.raises(ValueError, match="masked"):
            seis.Patch([np.ma.masked_less([1.0, 2.0], 1.5)], {}, ("channel", "time"))

    def test_lists_are_taken(self):
        assert seis.Patch([[1.0, 2.0]], {}, ("x", "time")).shape == (1, 2)

    def test_no_dimensions(self):
        patch = seis.Patch(np.float64(3.0), {}, ())
        assert patch.shape == () and patch.size == 1 and patch.data == 3.0

    def test_as_an_array(self):
        patch = make_patch()
        assert np.shares_memory(np.asarray(patch), patch.data)
        own = np.array(patch, dtype="f8")
        assert own.flags.writeable and own.dtype == "f8"


class TestMetadata:
    def test_shape_and_dims(self):
        patch = make_patch(n=10)
        assert patch.dims == ("seed_id", "time")
        assert patch.shape == (2, 10)
        assert (patch.ndim, patch.size) == (2, 20)
        assert patch.get_axis("time") == 1
        with pytest.raises(ValueError, match="'depth' is not one of"):
            patch.get_axis("depth")

    def test_coords(self):
        patch = make_patch(n=10)
        assert patch.coords is patch.coords
        assert list(patch.coords)[:2] == ["seed_id", "time"]
        assert len(patch.coords) == 6 and "station" in patch.coords
        assert patch.coords.dims == patch.dims
        assert patch.coords.dim_map["station"] == ("seed_id",)
        with pytest.raises(KeyError):
            patch.coords["depth"]
        with pytest.raises(TypeError):
            patch.coords["time"] = 1
        with pytest.raises(ValueError, match="depth"):
            patch.get_coord("depth")
        assert "station (seed_id) 2: ANMO, COLA" in repr(patch.coords)

    def test_times(self):
        time = make_patch(n=10).get_array("time")
        assert time.dtype == "M8[ns]" and not time.flags.writeable
        assert time[3] == ns(0.03)

    def test_text_compares_with_text(self):
        """As in DASCore: a label, the labels, and those of a file."""
        patch = make_patch()
        station = patch.get_array("station")
        assert station.dtype == patch.get_coord("station").dtype == "<U4"
        assert station[0] == "ANMO" and "COLA" in station
        assert (station == "COLA").tolist() == [False, True]
        assert patch.select(station=station == "COLA").shape[0] == 1
        assert patch.select(station=station[1:]).get_array("station")[0] == "COLA"
        assert not station.flags.writeable and not station.flags.owndata
        with pytest.raises(ValueError, match="read-only"):
            station[0] = "X"
        for labels in ([], [""], ["a", "\u00e9\u4e2d\U0001f30d", ""]):
            coord = seis.get_coord(labels)
            assert coord.values.tolist() == labels
            assert coord.dtype == coord.values.dtype
            assert pickle.loads(pickle.dumps(coord)) == coord

    def test_attrs(self):
        attrs = {
            "text": "x",
            "n": 3,
            "gain": 2.5,
            "on": np.True_,
            "count": np.uint8(3),
            "none": None,
            "start": UTCDateTime(5),
            "length": datetime.timedelta(seconds=2),
            "lag": pd.Timedelta("5ns"),
            "codes": ["a", "b"],
            "data_units": "m/s",
        }
        patch = seis.Patch(np.zeros(3), {}, ("time",), attrs)
        held = patch.attrs
        assert held["start"] == np.datetime64(5, "s")
        assert held["length"] == np.timedelta64(2, "s")
        assert held["lag"] == np.timedelta64(5, "ns") and held["count"] == 3
        assert held["codes"] == ("a", "b")
        assert held["on"] is True and held["none"] is None
        assert {k: held[k] for k in ("text", "n", "gain", "data_units")} == {
            "text": "x",
            "n": 3,
            "gain": 2.5,
            "data_units": "m/s",
        }
        with pytest.raises(TypeError):
            held["n"] = 4
        with pytest.raises(ValueError, match='"x" holds a dict'):
            seis.Patch(np.zeros(3), {}, ("time",), {"x": {}})

    def test_update_attrs(self):
        patch = make_patch()
        new = patch.update_attrs(gain=2.0, tag="other")
        assert (new.attrs["gain"], new.attrs["tag"]) == (2.0, "other")
        assert "gain" not in patch.attrs
        assert np.shares_memory(new.data, patch.data)
        # A code is a coordinate: an attr beside it would change nothing.
        with pytest.raises(ValueError, match="station is a coordinate of seed_id,"):
            patch.update_attrs(station="ABC", gain=2.0)

    def test_update(self):
        """Other samples under the same labels."""
        patch = make_patch().update_attrs(data_units="m", data_id="a")
        data = np.arange(1, 201).reshape(2, 100)
        new = patch.update(data=data)
        assert new.dtype == data.dtype and np.shares_memory(new.data, data)
        assert new.coords == patch.coords and new.dims == patch.dims
        # (two patches of one `data_id` are equal without reading them)
        assert new != patch
        assert new.attrs["data_units"] == "m" and "data_id" not in new.attrs
        assert patch.update(patch.data.tolist()).dtype == "f8"
        match = r"data: shape \(2, 99\) for a patch of \(2, 100\); give .*coordinates"
        for wrong in (data[:, 1:], data[:, 1:].tolist()):
            with pytest.raises(ValueError, match=match):
                patch.update(wrong)
        with pytest.raises(ValueError, match="masked"):
            patch.update(np.ma.masked_less(data, 5))

    def test_repr(self):
        text = repr(make_patch())
        assert text.splitlines()[0] == "<seis.Patch (seed_id: 2, time: 100) float32>"
        time = "time: 100: 2024-01-01T00:00:00 to 2024-01-01T00:00:00.99, step 0.01 s"
        assert time in text
        assert "tag='IU.00.BHZ'" in text
        bare = repr(seis.Patch(np.zeros((2, 0)), {"x": [0.5, 2]}, ("x", "time")))
        assert "x: 2: 0.5, 2" in bare and "time: 0 without labels" in bare
        held = {"shot_time": START, "gain": 0.0, "tag": "", "notes": []}
        dated = repr(make_patch().update_attrs(**held))
        assert "shot_time=" in dated and "gain=0.0" in dated
        assert "tag=" not in dated and "notes=" not in dated
        assert "attrs: " in repr(make_patch().update_attrs(**{"": "empty"}))

    def test_wrong_construction(self):
        data = np.zeros((2, 3))
        with pytest.raises(ValueError, match="1 names for 2 dimensions"):
            seis.Patch(data, {}, "time")
        with pytest.raises(ValueError, match="'station' is not a dimension"):
            seis.Patch(data, {"station": ["A", "B"]}, ("x", "time"))
        with pytest.raises(ValueError, match="shape"):
            seis.Patch(data, {"time": np.arange(4)}, ("x", "time"))
        with pytest.raises(ValueError):
            seis.Patch(data, {"q": ("depth", [1, 2])}, ("x", "time"))
        with pytest.raises(ValueError, match="twice"):
            seis.Patch(data, {}, ("x", "x"))


class TestEquality:
    def test_equal_patches(self):
        assert make_patch() == make_patch()
        assert make_patch() != make_patch(step=0.02)
        assert make_patch() != make_patch(stations=("ANMO", "KONO"))
        assert make_patch() != make_patch(tag="other")
        assert make_patch() != make_patch(n=99)
        assert make_patch(data_units="m/s") == make_patch(data_units="m / s")
        assert make_patch(data_units="m/s") != make_patch(data_units="m")
        assert make_patch(data_units="m/s") != make_patch()
        assert make_patch(data_category="") == make_patch()
        assert make_patch() != 3
        patch = make_patch()
        data = patch.data.copy()
        data[0, 0] = -1
        assert patch != seis.Patch(data, patch.coords, patch.dims, patch.attrs)
        assert patch == seis.Patch(patch.data, patch.coords, patch.dims, patch.attrs)

    def test_itself(self):
        patch = seis.Patch([np.nan], {}, "time")
        assert copy.copy(patch) is patch and copy.deepcopy(patch) is patch
        assert patch != patch  # as numpy and DASCore: NaN equals nothing

    def test_unhashable(self):
        with pytest.raises(TypeError):
            hash(make_patch())

    def test_pickle(self):
        patch = make_patch(step=Fraction(1, 3), gain=1.5)
        back = pickle.loads(pickle.dumps(patch))
        assert back == patch
        assert back.attrs["gain"] == 1.5
        assert back.get_coord("time").step_exact == Fraction(1, 3)

    @pytest.mark.parametrize("shape", [(0,), (2, 0, 4), (3, 0)])
    def test_pickle_without_samples(self, shape):
        patch = seis.Patch(np.zeros(shape, "f4"), {}, ("x", "y", "z")[: len(shape)])
        back = pickle.loads(pickle.dumps(patch))
        assert back == patch and back.dtype == "f4" and back.shape == shape


class TestSelect:
    def test_time_ranges(self):
        patch = make_patch()
        half = patch.select(time=(ns(0.25), ns(0.5)))
        assert half.shape == (2, 26)  # both ends kept
        assert half.get_array("time")[[0, -1]].tolist() == [
            ns(0.25).astype(int),
            ns(0.5).astype(int),
        ]
        assert np.shares_memory(half.data, patch.data)
        np.testing.assert_array_equal(half.data, patch.data[:, 25:51])

    @pytest.mark.parametrize(
        "end",
        [
            ns(0.5),
            ns(0.5).astype("M8[ms]"),
            UTCDateTime("2024-01-01T00:00:00.5"),
            datetime.datetime(2024, 1, 1, microsecond=500000),
            pd.Timestamp("2024-01-01T00:00:00.5"),
            "2024-01-01T00:00:00.5",
            UTCDateTime("2024-01-01").timestamp + 0.5,
        ],
    )
    def test_kinds_of_times(self, end):
        patch = make_patch()
        assert patch.select(time=(None, end)).shape == (2, 51)
        assert patch.select(time=slice(end, ...)).shape == (2, 50)
        assert patch.select(time=[end, None]).shape == (2, 50)

    @pytest.mark.parametrize(
        "end",
        [
            UTCDateTime(ns=1_704_067_200_000_000_001),
            pd.Timestamp("2024-01-01T00:00:00.000000001"),
            pd.Timestamp("2024-01-01T01:00:00.000000001+01:00"),
            "2024-01-01T00:00:00.000000001",
            "2024-01-01 00:00:00.000000001Z",
        ],
    )
    def test_times_to_the_nanosecond(self, end):
        patch = seis.Patch(np.zeros(3), {"time": START + np.arange(3)}, "time")
        assert patch.select(time=(end, None)).shape == (2,)

    @given(st.integers(0, 4 * 10**15))
    def test_seconds_are_the_decimal_written(self, micros):
        """A float of today's seconds is 0.1 to 0.2 microseconds from the
        time it was written as."""
        seconds = micros / 10**6
        time = np.arange(micros * 1000 - 1, micros * 1000 + 2).astype("M8[ns]")
        patch = seis.Patch(np.zeros(3), {"time": time}, "time")
        assert patch.select(time=(seconds, None)).shape == (2,)

    def test_labels(self):
        patch = make_patch(stations=("ANMO", "COLA", "ANTO"))
        assert patch.select(station="COLA").get_array("station").tolist() == ["COLA"]
        assert patch.select(station="AN*").shape == (2, 100)
        assert patch.select(station=["COLA", "ANTO"]).shape == (2, 100)
        assert patch.select(station={"COLA"}).shape == (1, 100)
        assert patch.select(station=np.array(["COLA"])).shape == (1, 100)
        assert patch.select(station=pa.array(["COLA"])).shape == (1, 100)
        assert patch.select(station="NONE").shape == (0, 100)
        with pytest.raises(ValueError, match="text is selected by"):
            patch.select(station=3)

    def test_numbers(self):
        patch = numbered(make_patch(stations=tuple("ABCDE")))
        assert patch.select(channel=(1, 2.5)).shape == (2, 100)
        assert patch.select(channel=(np.int64(1), np.float32(3))).shape == (3, 100)

    def test_durations(self):
        lag = seis.get_coord(start=np.timedelta64(-1, "s"), step=0.5, shape=5)
        patch = seis.Patch(np.arange(5.0), {"lag": lag}, "lag")
        assert patch.select(lag=(0, None)).shape == (3,)
        assert patch.select(lag=(-0.5, np.timedelta64(500, "ms"))).shape == (3,)
        with pytest.raises(ValueError, match="out of range"):
            patch.select(lag=(0, 1e300))

    def test_samples(self):
        patch = make_patch()
        assert patch.select(time=(10, 20), samples=True).shape == (2, 10)
        assert patch.select(time=(-10, None), samples=True).shape == (2, 10)
        assert patch.select(seed_id=1, samples=True).shape == (1, 100)
        assert patch.select(seed_id=None, samples=True).shape == (2, 100)
        with pytest.raises(ValueError, match="samples are an int"):
            patch.select(time="1", samples=True)
        assert patch.select(seed_id=7, samples=True).shape == (0, 100)
        with pytest.raises(ValueError, match="does not fit a 64-bit integer"):
            patch.select(time=(0, 2**63), samples=True)

    def test_open_queries(self):
        patch = make_patch()
        assert patch.select(time=None, station=...) == patch
        assert patch.select() == patch

    @pytest.mark.parametrize(
        ("query", "error"),
        [
            ({"depth": (0, 1)}, ValueError),
            ({"time": 3}, ValueError),
            ({"time": (1, 2, 3)}, ValueError),
            ({"time": slice(None, None, 2)}, ValueError),
            ({"time": (np.datetime64("NaT", "ns"), None)}, ValueError),
            ({"time": (None, np.nan)}, ValueError),
            ({"channel": (np.nan, None)}, ValueError),
            ({"time": (np.datetime64("2500-01-01"), None)}, ValueError),
            ({"time": ("2500-01-01", None)}, ValueError),
            ({"time": (object(), None)}, TypeError),
            ({"time": (True, None)}, TypeError),
            ({"time": ("not a time", None)}, ValueError),
            ({"channel": (2**70, None)}, ValueError),
            ({"channel": (np.uint64(2**63), None)}, ValueError),
            ({"channel": np.array([True, False, True])}, IndexError),
            ({"channel": np.array([[0, 1]])}, ValueError),
            ({"channel": np.array([1j])}, ValueError),
            ({"channel": np.array([2**63], dtype="uint64")}, ValueError),
            ({"channel": np.array(["0"])}, TypeError),
            ({"time": np.array([0.0])}, TypeError),
            ({"time": np.array(["2500-01-01"], "datetime64[s]")}, ValueError),
            ({"station": np.array([1])}, ValueError),
            ({"station": 1}, ValueError),
            ({"samples": True, "time": np.array([True])}, ValueError),
            ({"samples": True, "time": "x"}, ValueError),
        ],
    )
    def test_wrong_queries(self, query, error):
        with pytest.raises(error):
            numbered(make_patch()).select(**query)

    @pytest.mark.parametrize("labels", [[], [1], [0, 1, 1]])
    def test_a_list_of_numbers_is_no_list_of_labels(self, labels):
        with pytest.raises(ValueError, match=r"in an array, np\.array"):
            numbered(make_patch()).select(channel=labels)

    @pytest.mark.parametrize(
        ("query", "kept"),
        [
            ({"channel": np.array([4, 0, 9, 0])}, [0, 4]),
            ({"channel": np.array([4, 0], dtype="uint8")}, [0, 4]),
            ({"channel": np.array([4.0, 0.5])}, [4]),
            ({"channel": np.array([])}, []),
            ({"channel": np.arange(5) % 2 == 1}, [1, 3]),
            ({"channel": pd.Series([2])}, [2]),
            ({"channel": np.array([3, 1, 99]), "samples": True}, [1, 3]),
            ({"station": np.array(["C", "A", "no"])}, [0, 2]),
            ({"station": np.array(["*"])}, [4]),
            ({"station": np.array(["B"])[0]}, [1]),
            ({"station": np.arange(5) > 2}, [3, 4]),
        ],
    )
    def test_arrays_and_masks(self, query, kept):
        """What an array holds is kept, in the order of the patch; its text is
        no pattern."""
        patch = numbered(make_patch(stations=("A", "B", "C", "D", "*")))
        for a, b in [(patch, patch.data), (patch.transpose(), patch.data.T)]:
            out = a.select(**query)
            at = out.dims.index("channel")
            np.testing.assert_array_equal(out.data, b.take(kept, axis=at))
            assert list(out.get_array("channel")) == kept

    def test_arrays_of_times(self):
        patch = make_patch()
        times = patch.get_array("time")
        out = patch.select(time=times[[50, 7, 7]].astype("datetime64[us]"))
        np.testing.assert_array_equal(out.data, patch.data[:, [7, 50]])
        coords = {"time": np.arange(3).astype("timedelta64[s]")}
        lags = seis.Patch(np.arange(3.0), coords, ("time",))
        out = lags.select(time=np.array([2000, 0], "timedelta64[ms]"))
        assert list(out.data) == [0.0, 2.0]

    def test_stations_apart_are_gathered(self):
        patch = make_patch(stations=("A", "B", "A"))
        out = patch.select(station="A")
        np.testing.assert_array_equal(out.data, patch.data[[0, 2]])


class TestTranspose:
    def test_orders(self):
        patch = make_patch()
        for dims in [("time", "seed_id"), ("time", ...), ()]:
            out = patch.transpose(*dims)
            assert out.dims == ("time", "seed_id")
            assert np.shares_memory(out.data, patch.data)
            np.testing.assert_array_equal(out.data, patch.data.T)
        with pytest.raises(ValueError):
            patch.transpose("depth", "time")


class TestCoord:
    def test_a_float_step_is_the_number_written(self):
        coord = seis.get_coord(start=START, step=1 / 2499.99, shape=10**9)
        assert coord.step_exact == Fraction(100, 249999)

    def test_start_step_shape(self):
        coord = seis.get_coord(start="2024-01-01", step=0.01, shape=100)
        assert coord.evenly_sampled and coord.sorted and not coord.reverse_sorted
        assert coord.step == np.timedelta64(10, "ms")
        assert coord.step_exact == Fraction(1, 100)
        assert (coord.min(), coord.max()) == (START, ns(0.99))
        assert (len(coord), coord.size, coord.shape) == (100, 100, (100,))
        assert coord.units == "s" and coord.dtype == "M8[ns]"
        assert coord == seis.get_coord(coord.values)
        assert coord != seis.get_coord(start="2024-01-01", step=0.02, shape=100)
        assert coord != 3
        assert seis.get_coord(coord) is coord

    @pytest.mark.parametrize(
        "step", [0.5, Fraction(1, 2), np.timedelta64(500, "ms"), np.float64(0.5)]
    )
    def test_steps_of_times(self, step):
        coord = seis.get_coord(start=UTCDateTime(0), step=step, shape=3)
        assert coord.step_exact == Fraction(1, 2)
        assert seis.get_coord(start=UTCDateTime(0), step=2, shape=3).step_exact == 2

    def test_a_step_does_not_drift(self):
        n = 1_000_000
        coord = seis.get_coord(start=START, step=Fraction(1, 3), shape=n)
        exact = np.arange(n, dtype=object) * 10**9 // 3
        np.testing.assert_array_equal(
            (coord.values - START).astype("i8"), exact.astype("i8")
        )

    def test_numbers(self):
        coord = seis.get_coord(start=0, stop=10, step=2, units="m")
        assert coord.values.tolist() == [0, 2, 4, 6, 8] and coord.units == "m"
        assert coord.step == 2
        uneven = seis.get_coord([0.0, 10.0, 25.0])
        assert uneven.step is None and uneven.step_exact is None
        assert not uneven.evenly_sampled and uneven.max() == 25.0
        down = seis.get_coord([3, 2, 1])
        assert down.reverse_sorted and not down.sorted

    def test_labels_are_read_only_views(self):
        coord = seis.get_coord([0.0, 10.0, 25.0])
        values = coord.values
        assert np.shares_memory(values, coord.values)
        assert not values.flags.owndata and values.base is not None
        with pytest.raises(ValueError, match="WRITEABLE"):
            values.flags.writeable = True
        assert np.asarray(coord).tolist() == [0, 10, 25]

    @pytest.mark.parametrize(
        "labels",
        [
            ["a", "bc"],
            np.array(["a", "bc"]),
            np.array(["a", "bc"], dtype=object),
            pa.array(["a", "bc"]),
            pd.Series(["a", "bc"]),
        ],
    )
    def test_text(self, labels):
        coord = seis.get_coord(labels)
        assert coord.values.tolist() == ["a", "bc"]
        with pytest.raises(TypeError, match="no least"):
            coord.min()
        assert coord.units is None and coord.step is None

    def test_objects_are_what_they_hold(self):
        """Numbers are never read as seconds since 1970."""
        numbers = np.array([1, 2, 5], dtype=object)
        assert seis.get_coord(numbers).values.tolist() == [1, 2, 5]
        halves = np.array([1, 2.5, np.nan], dtype=object)
        assert seis.get_coord(halves).dtype == "f8"
        times = np.array([np.datetime64("2024-01-01"), None], dtype=object)
        assert np.isnat(seis.get_coord(times).values).tolist() == [False, True]
        for wrong in ([1, None, 3], [1, datetime.datetime(2024, 1, 1)]):
            with pytest.raises(ValueError, match="numbers beside"):
                seis.get_coord(wrong)
        for wrong in (["A", None], np.array(["A", 1], dtype=object)):
            with pytest.raises(ValueError, match="text labels must not be missing"):
                seis.get_coord(wrong)

    def test_big_endian_labels(self):
        days = np.array(["2024-01-01", "2024-01-02", "2024-01-05"], "M8[ns]")
        for labels in (days, days - days[0], days.astype("i8"), np.arange(3.0)):
            other = labels.astype(labels.dtype.newbyteorder())
            np.testing.assert_array_equal(seis.get_coord(other).values, labels)

    def test_wrong_text(self):
        with pytest.raises(ValueError, match="one dimension"):
            seis.get_coord([["a", "b"]])
        with pytest.raises(ValueError):
            seis.get_coord(pa.array(["a", None]))

    @pytest.mark.parametrize(
        "times",
        [
            np.array(["2024-01-01", "2024-01-02"], "M8[D]"),
            [UTCDateTime(2024, 1, 1), UTCDateTime(2024, 1, 2)],
            [datetime.datetime(2024, 1, 1), datetime.datetime(2024, 1, 2)],
            pd.to_datetime(["2024-01-01", "2024-01-02"]),
        ],
    )
    def test_labels_of_times(self, times):
        coord = seis.get_coord(times)
        assert coord.dtype == "M8[ns]"
        assert coord.values[1] - coord.values[0] == np.timedelta64(1, "D")

    def test_durations(self):
        coord = seis.get_coord(np.array([1, 2], "m8[ms]"))
        assert coord.dtype == "m8[ns]" and coord.step == np.timedelta64(1, "ms")
        assert "0.001, 0.002" in repr(coord)

    def test_two_dimensions(self):
        values = np.arange(12.0).reshape(3, 4) ** 2
        patch = seis.Patch(
            np.zeros((3, 4)), {"depth": (("x", "time"), values)}, ("x", "time")
        )
        np.testing.assert_array_equal(patch.get_array("depth"), values)
        assert patch.coords.dim_map["depth"] == ("x", "time")
        assert pickle.loads(pickle.dumps(patch)) == patch

    def test_no_dimension(self):
        coords = {"gauge": (None, 10.0), "sites": ((), ["a", "b", "c"])}
        patch = seis.Patch(np.zeros(4), coords, "time")
        assert patch.coords.dim_map["gauge"] == () == patch.coords.dim_map["sites"]
        assert patch.get_array("gauge") == 10.0
        assert len(patch.coords["gauge"]) == 0
        assert "10" in repr(patch) and "a, b, c" in repr(patch)

    def test_blank(self):
        coord = seis.get_coord(shape=4)
        assert coord.shape == (4,) and "without labels" in repr(coord)
        with pytest.raises(TypeError, match="no labels"):
            coord.max()
        assert pickle.loads(pickle.dumps(coord)) == coord

    def test_only_the_step_of_dates_has_a_unit(self):
        after = np.array([0, 1, 5, 7], "m8[s]")
        first, last = "2024-01-01T00:00:00", "2024-01-01T00:00:07"
        for labels, shown in (
            (START + after[:0], "0 without labels"),
            (START + after[:1], f"1: {first}"),
            (START + after, f"4: {first} to {last}"),
            (
                seis.get_coord(start=START, step=1, shape=8),
                f"8: {first} to {last}, step 1 s",
            ),
            (after, "4: 0 to 7 s"),
        ):
            assert repr(seis.get_coord(labels)) == f"<seis.Coord {shown}>"

    @pytest.mark.parametrize(
        "coord",
        [
            lambda: seis.get_coord([1.0, 5.0, 6.0]),
            lambda: seis.get_coord(np.array([1, 5, 6], "i4")),
            lambda: seis.get_coord(np.array([1.5, 5.0, 6.0], "f4")),
            lambda: seis.get_coord(np.array([1, 5, 6], "M8[s]")),
            lambda: seis.get_coord(np.array([1, 5, 6], "m8[us]")),
            lambda: seis.get_coord(start=START, step=0.01, shape=5),
            lambda: seis.get_coord(start=0, step=1, shape=5),
            lambda: seis.get_coord(shape=(2, 3)),
        ],
    )
    def test_the_dtype_is_that_of_the_labels(self, coord):
        coord = coord()
        assert coord.dtype == coord.values.dtype

    def test_labels_are_not_made_to_tell_of_them(self):
        """There is no memory for these."""
        time = seis.get_coord(start=START, step=0.001, shape=10**12)
        assert time.dtype == "M8[ns]" and time.min() == START
        assert "1000000000000" in repr(time) and time.evenly_sampled

    def test_no_label_is_found_without_labels(self):
        time = seis.get_coord(start="2024-01-01", step=0.01, shape=50)
        patch = seis.Patch(np.zeros((3, 50)), {"time": time}, ("channel", "time"))
        why = "channel has no labels: give positions with samples=True"
        spool = seis.Spool([numbered(make_patch()), patch])
        for held, values in ((patch, (0, (0, 1), "ANMO")), (spool, (0, "ANMO"))):
            for value in values:
                with pytest.raises(ValueError, match=why):
                    held.select(channel=value)
            for samples in (False, True):
                with pytest.raises(ValueError, match="no labels, which correlate"):
                    held.correlate(channel=0, samples=samples)
        assert len(spool.select(channel=(0, 1))) == 1  # (what has none in it goes)
        assert patch.select(channel=(0, 1), samples=True).shape == (1, 50)

    @pytest.mark.parametrize(
        "coord",
        [
            lambda: seis.get_coord(["a", "bc"]),
            lambda: seis.get_coord([1.0, 5.0, 6.0], units="m"),
            lambda: seis.get_coord(start=0.1, step=0.1, shape=7),
            lambda: seis.get_coord(start=START, step=Fraction(1, 3), shape=1),
            lambda: seis.get_coord(shape=(2, 3)),
        ],
    )
    def test_pickle(self, coord):
        coord = coord()
        back = pickle.loads(pickle.dumps(coord))
        assert back == coord
        assert back.step_exact == coord.step_exact and back.units == coord.units

    def test_a_grid_that_starts_between_nanoseconds(self):
        coord = seis.get_coord(start=START, step=Fraction(1, 3), shape=10)
        patch = seis.Patch(np.zeros(10), {"time": coord}, "time")
        cut = patch.select(time=(1, None), samples=True).get_coord("time")
        back = pickle.loads(pickle.dumps(cut))
        np.testing.assert_array_equal(back.values, coord.values[1:])

    def test_wrong(self):
        with pytest.raises(TypeError, match=r"seis\.get_coord"):
            type(seis.get_coord([1]))()
        with pytest.raises(ValueError, match="masked"):
            seis.get_coord(np.ma.masked_less([1, 2], 2))
        with pytest.raises(ValueError, match="start: "):
            seis.get_coord(start=object(), step=1, shape=3)
        none = types.SimpleNamespace(numerator=1, denominator=0)
        for step in (object(), "x", np.nan, np.datetime64(1, "s"), none):
            with pytest.raises((ValueError, TypeError)):
                seis.get_coord(start=START, step=step, shape=3)
        with pytest.raises(ValueError):
            seis.get_coord(np.array([1j, 2j]))
        with pytest.raises(ValueError, match="shape: "):
            seis.get_coord(start=0, step=1, shape=-1)


LABELS = hnp.arrays(
    st.sampled_from(["f4", "f8", "i4", "u2", "M8[ns]", "m8[ns]", "?", "i8"]),
    hnp.array_shapes(min_dims=0, max_dims=2, min_side=0, max_side=6),
)


class TestFuzz:
    """The bindings refuse with a ValueError (or a TypeError for a value of
    the wrong type), or succeed; they never crash."""

    @given(labels=LABELS)
    @settings(max_examples=150, deadline=None)
    def test_labels(self, labels):
        try:
            coord = seis.get_coord(labels)
        except ValueError:
            return
        assert coord.shape == labels.shape
        assert repr(coord)

    @given(
        data=hnp.arrays(
            st.sampled_from(["f4", "i2"]),
            hnp.array_shapes(min_dims=0, max_dims=3, min_side=0, max_side=5),
        ),
        order=st.randoms(),
        ends=st.tuples(st.integers() | st.floats(), st.integers() | st.floats()),
        samples=st.booleans(),
    )
    @settings(max_examples=200, deadline=None)
    def test_select_is_numpys(self, data, order, ends, samples):
        dims = ["x", "y", "z"][: data.ndim]
        axes = list(range(data.ndim))
        order.shuffle(axes)
        patch = seis.Patch(
            data, {d: np.arange(n) for d, n in zip(dims, data.shape, strict=True)}, dims
        ).transpose(*(dims[a] for a in axes))
        expected = data.transpose(axes)
        np.testing.assert_array_equal(patch.data, expected)
        for dim in dims:
            axis = patch.get_axis(dim)
            try:
                out = patch.select(samples=samples, **{dim: ends})
            except (ValueError, TypeError):
                continue
            x = np.arange(expected.shape[axis])
            low, high = ends
            if samples:
                kept = x[low:high]
            else:  # (the ends in either order)
                if low > high:
                    low, high = high, low
                kept = x[~(x < low) & ~(x > high)]
            np.testing.assert_array_equal(
                out.data, np.take(expected, kept, axis=axis), err_msg=f"{low}, {high}"
            )


CENSUS = """
import sys, seis
from seis.test import thread_census
before = thread_census()
for patch in seis.spool(sys.argv[1]):
    patch.data
after = thread_census()
print(*(after[kind] - before[kind] for kind in ("seis", "unnamed", "named")))
"""


@pytest.mark.skipif(not os.path.exists("/proc/self/task"), reason="needs /proc")
def test_threads_are_the_engines_own(tmp_path):
    """Files are decoded on dasrust's named pool, with seis's number of
    threads, and no other is started."""
    data = np.random.default_rng(0).integers(-99, 99, 400_000).astype("i4")
    header = {"network": "IU", "channel": "BHZ"}
    stream = Stream(Trace(data, {**header, "station": s}) for s in "ABCD")
    stream.write(tmp_path / "day.mseed", "MSEED")
    env = {**os.environ, "RAYON_NUM_THREADS": "3"}
    env.pop("DASRUST_NUM_THREADS", None)
    out = subprocess.run(
        [sys.executable, "-c", CENSUS, str(tmp_path / "day.mseed")],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert out.split() == ["0", "0", "3"]


BARE = """
import datetime, sys
import numpy as np, seis
time = seis.get_coord(start="2024-01-01", step=0.01, shape=1000)
patch = seis.Patch(np.zeros((2, 1000)), {"time": time}, ("channel", "time"))
patch = patch.select(time=("2024-01-01T00:00:02", datetime.datetime(2024, 1, 2)))
assert patch.shape == (2, 800)
repr(patch)
print(*{"obspy", "pandas", "pyarrow"} & set(sys.modules))
"""


def test_patches_need_no_other_package():
    """Patches are made and selected without importing ObsPy or pandas."""
    out = subprocess.run(
        [sys.executable, "-c", BARE], check=True, capture_output=True, text=True
    )
    assert out.stdout.strip() == ""
