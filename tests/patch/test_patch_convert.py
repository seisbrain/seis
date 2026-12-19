"""Patches and spools to and from ObsPy, xarray and DASCore."""

from __future__ import annotations

import sys
from fractions import Fraction

import numpy as np
import obspy
import pytest
import xarray as xr
from patch_helpers import START, make_patch

import seis


class TestObsPy:
    def test_round_trip_of_a_stream(self):
        stream = obspy.read()
        spool = seis.Spool.from_obspy(stream)
        assert [p.dims for p in spool] == [("channel", "time")] * 3
        for a, b in zip(spool.to_obspy(), stream, strict=True):
            assert type(a) is obspy.Trace
            assert a.id == b.id and a.stats.starttime == b.stats.starttime
            assert a.stats.delta == b.stats.delta
            np.testing.assert_array_equal(a.data, b.data)
            a.data[0] = 1  # its own samples

    def test_aligned_traces_make_one_patch(self):
        stream = obspy.read()
        patch = seis.Patch.from_obspy(stream)
        assert patch.shape == (3, 3000)
        assert patch.get_array("seed_channel").to_pylist() == ["EHZ", "EHN", "EHE"]
        assert patch.get_array("source_id")[0].as_py() == "FDSN:BW_RJOB__E_H_Z"
        assert patch.attrs["tag"] == "BW..EHZ"
        assert patch.get_coord("time").step_exact == Fraction(1, 100)
        assert seis.Patch.from_obspy(patch.to_obspy()) == patch

    def test_samples_are_copied_unless_read_only(self):
        trace = obspy.read()[0]
        patch = seis.Patch.from_obspy(trace)
        assert not np.shares_memory(patch.data, trace.data)
        trace = seis.waveform.from_obspy(trace)
        assert np.shares_memory(seis.Patch.from_obspy(trace).data, trace.data)

    def test_other_channel_codes(self):
        for channel, source in (("XY12", "XY12"), ("", "__")):
            trace = obspy.Trace(np.zeros(3), {"channel": channel, "station": "A"})
            patch = seis.Patch.from_obspy(trace)
            assert patch.get_array("source_id")[0].as_py() == f"FDSN:_A__{source}"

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

    def test_refusals(self):
        with pytest.raises(ValueError, match="at most one other"):
            seis.Patch(np.zeros((2, 2)), {}, ("x", "y")).to_obspy()
        with pytest.raises(ValueError, match="not evenly sampled"):
            seis.Patch(np.zeros(3), {"time": [0, 1, 5]}, "time").to_obspy()
        stream = obspy.read()
        stream[1].stats.starttime += 1
        with pytest.raises(ValueError, match="differ in starttime"):
            seis.Patch.from_obspy(stream)
        with pytest.raises(ValueError, match="is empty"):
            seis.Patch.from_obspy(obspy.Stream())
        stream[0].data = np.ma.masked_less(stream[0].data, 0)
        with pytest.raises(ValueError, match="masked"):
            seis.Patch.from_obspy(stream[0])


class TestXarray:
    def test_round_trip(self):
        patch = make_patch(data_units="m/s", gain=None).transpose()
        array = patch.to_xarray()
        assert array.dims == ("time", "channel")
        assert np.shares_memory(array.values, patch.data)
        assert array.attrs["units"] == "m/s" and "gain" not in array.attrs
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
        patch = make_patch(stations=("ANMO", "COLA", "ANTO"))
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
