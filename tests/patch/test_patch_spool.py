"""`seis.Spool` and `seis.spool()`."""

from __future__ import annotations

import pickle
from fractions import Fraction

import numpy as np
import obspy
import pytest
from patch_helpers import START, make_patch

import seis
import seis.exceptions as se


def hours(*firsts, n=100, **kwargs):
    """Patches of `n` samples at 100 Hz from these samples."""
    return [
        make_patch(n=n, start=START + np.timedelta64(10 * k, "ms"), **kwargs)
        for k in firsts
    ]


@pytest.fixture(scope="module")
def stream():
    """Two stations with three components, 30 s."""
    st = obspy.read()
    other = st.copy()
    for trace in other:
        trace.stats.station = "FUR"
        trace.data = trace.data * 2
    return st + other


class TestContainer:
    def test_iteration_and_indexing(self):
        patches = hours(0, 200, 400)
        spool = seis.Spool(patches)
        assert len(spool) == 3
        assert list(spool) == patches
        assert spool[0] == patches[0] and spool[-1] == patches[2]
        assert isinstance(spool[1:], seis.Spool)
        assert list(spool[::-1]) == patches[::-1]
        for index in (3, -4):
            with pytest.raises(IndexError, match="a spool of 3"):
                spool[index]
        with pytest.raises((TypeError, AttributeError)):
            spool["a"]
        assert repr(spool) == "<seis.Spool of 3 patches>"
        assert repr(spool[:1]) == "<seis.Spool of 1 patch>"

    def test_empty(self):
        spool = seis.Spool()
        assert len(spool) == 0 and list(spool) == []
        assert len(spool.chunk(time=None)) == 0

    def test_only_patches(self):
        with pytest.raises(TypeError, match=r"str is not a seis\.Patch"):
            seis.Spool(["a"])
        patch = make_patch()
        assert list(seis.Spool(patch)) == [patch]

    def test_pickle(self):
        spool = seis.Spool(hours(0, 200))
        assert pickle.loads(pickle.dumps(spool)) == spool

    def test_equality(self, stream, tmp_path):
        """As DASCore's: equal patches in the same order, no file read."""
        spool = seis.Spool(hours(0, 100))
        assert spool == seis.Spool(hours(0, 100))
        assert spool != seis.Spool(hours(100, 0)) and spool != spool[:1]
        assert spool != list(spool)
        # joined, so not read yet, and without the id that files give
        assert spool.chunk(time=None) == seis.Spool(hours(0, 100)).chunk(time=None)
        first, last = spool
        silent = seis.Patch(last.data * 0, last.coords, last.dims, last.attrs)
        assert spool.chunk(time=None) != seis.Spool([first, silent]).chunk(time=None)
        paths = [tmp_path / "a.mseed", tmp_path / "b.mseed"]
        stream.write(paths[0], "MSEED")
        files = seis.spool(paths[0])
        assert files == seis.spool(paths[0])
        assert files.select(station="FUR") != files
        other = stream.copy()
        other[0].data = other[0].data + 1
        other.write(paths[1], "MSEED")
        assert files != seis.spool(paths[1])
        with pytest.raises(TypeError, match="unhashable"):
            hash(spool)


class TestSelect:
    def test_attrs_and_labels(self):
        spool = seis.Spool(
            [
                make_patch(stations=("A",), tag="x", gain=1),
                make_patch(stations=("B",), tag="y", gain=2),
            ]
        )
        assert len(spool.select(tag="x")) == 1
        assert len(spool.select(tag=["x", "y"])) == 2
        assert len(spool.select(gain=2)) == 1
        assert len(spool.select(gain=(0, 5))) == 2
        assert len(spool.select(gain=None)) == 2
        assert len(spool.select(station="B")) == 1
        assert len(spool.select(station="[AB]")) == 2
        assert len(spool.select(station="C")) == 0
        with pytest.raises(ValueError, match="text is selected by"):
            spool.select(station=("A", "B"))

    def test_numbers_are_times_wherever_the_times_are(self):
        strain = seis.Patch(np.zeros(3), {"distance": [0.0, 1.0, 2.0]}, "distance")
        spool = seis.Spool([strain, *hours(0, 200)])
        start = START.astype("i8") / 1e9
        assert len(spool.select(time=(start + 1.5, start + 2.5))) == 1

    @pytest.mark.parametrize(
        "end", ["2024-01-01T00:00:02.5", START + np.timedelta64(2500, "ms"), None]
    )
    def test_times_cut_the_members(self, end):
        spool = seis.Spool(hours(0, 200, 400))
        if end is None:  # seconds since 1970, past what float nanoseconds hold
            end = float(START.astype("i8") // 10**9) + 2.5
        cut = spool.select(time=(None, end))
        assert [p.shape for p in cut] == [(2, 100), (2, 51)]

    def test_samples(self):
        spool = seis.Spool(hours(0, 200))
        cut = spool.select(time=(5, 10), samples=True)
        assert [p.shape for p in cut] == [(2, 5), (2, 5)]

    def test_unknown_names(self):
        with pytest.raises(ValueError, match="depth"):
            seis.Spool(hours(0)).select(depth=(0, 1))


class TestChunk:
    def test_adjacent_patches_join(self):
        whole = make_patch(n=300)
        parts = [whole.select(time=(k, k + 100), samples=True) for k in (200, 0, 100)]
        (joined,) = seis.Spool(parts).chunk(time=None)
        np.testing.assert_array_equal(joined.get_array("time"), whole.get_array("time"))
        np.testing.assert_array_equal(joined.data, whole.data)

    def test_a_gap_below_the_tolerance_closes(self):
        """As DASCore: the labels after it move onto one even grid."""
        late = make_patch(start=START + np.timedelta64(1002, "ms"))
        (joined,) = seis.Spool([make_patch(), late]).chunk(time=None)
        assert joined.shape == (2, 200)
        assert joined.get_coord("time").max() == START + np.timedelta64(1990, "ms")

    def test_gaps_stay(self):
        spool = seis.Spool(hours(0, 100, 250)).chunk(time=...)
        assert [p.shape for p in spool] == [(2, 200), (2, 100)]

    def test_dtypes_stay_apart(self):
        (first, then) = hours(0, 100)
        counts = seis.Patch(then.data.astype("i4"), then.coords, then.dims, then.attrs)
        spool = seis.Spool([first, counts, *hours(200)]).chunk(time=None)
        assert [p.dtype for p in spool] == ["f4", "f4", "i4"]
        assert pickle.loads(pickle.dumps(spool)) == spool
        assert len(spool.to_obspy()) == 6

    def test_what_cannot_join_is_refused_at_once(self):
        """Not when the patch is taken from the spool."""
        near, far = (
            seis.Patch(np.zeros(2), {"distance": coord}, "distance")
            for coord in (
                seis.get_coord([0.0, 1.0], units="m"),
                seis.get_coord([200.0, 300.0], units="cm"),
            )
        )
        with pytest.raises(NotImplementedError, match="in several units"):
            seis.Spool([near, far]).chunk(distance=None)

    def test_patches_without_samples_are_left_out(self):
        spool = seis.Spool([make_patch(), make_patch(n=700)])
        late = spool.select(time=(500, 600), samples=True)
        assert [p.shape for p in late.chunk(time=None)] == [(2, 100)]

    def test_conflicts(self):
        first, then = hours(0, 100)
        spool = seis.Spool([first.update_attrs(gain=1), then.update_attrs(gain=2)])
        with pytest.raises(ValueError, match=r"gain .*update_attrs\(name=None\)"):
            spool.chunk(time=None)
        (joined,) = seis.Spool(p.update_attrs(gain=None) for p in spool).chunk(
            time=None
        )
        assert joined.attrs.get("gain") is None and joined.shape == (2, 200)

    def test_wrong_use(self):
        spool = seis.Spool(hours(0))
        with pytest.raises(TypeError, match="one dimension"):
            spool.chunk()
        with pytest.raises(NotImplementedError, match="to_dascore"):
            spool.chunk(time=10)
        with pytest.raises(ValueError, match="depth"):
            spool.chunk(depth=None)


class TestFiles:
    @pytest.mark.parametrize("encoding", ["STEIM2", "FLOAT64"])
    def test_miniseed_is_read_as_obspy_reads_it(self, stream, tmp_path, encoding):
        path = tmp_path / "day.mseed"
        for trace in stream:
            trace.data = trace.data.astype("i4" if encoding == "STEIM2" else "f8")
        stream.write(path, "MSEED", encoding=encoding)
        spool = seis.spool(path)
        # one patch for each channel code, its stations along `channel`
        assert [p.shape for p in spool] == [(2, 3000)] * 3
        expected = sorted(obspy.read(path), key=lambda tr: tr.id)
        back = sorted(spool.to_obspy(), key=lambda tr: tr.id)
        for a, b in zip(back, expected, strict=True):
            assert a.id == b.id
            assert a.stats.starttime == b.stats.starttime
            assert a.stats.sampling_rate == b.stats.sampling_rate
            np.testing.assert_array_equal(a.data, b.data)
        one = spool.select(station="FUR", seed_channel="EHZ")
        assert len(one) == 1 and one[0].shape == (1, 3000)

    def test_sac_is_read_as_obspy_reads_it(self, stream, tmp_path):
        path = tmp_path / "one.sac"
        stream[0].write(str(path), "SAC")
        (patch,) = seis.spool(str(path))
        (back,) = patch.to_obspy()
        (expected,) = obspy.read(path)
        assert back.id == expected.id
        assert abs(back.stats.starttime - expected.stats.starttime) < 1e-6
        assert back.stats.delta == pytest.approx(expected.stats.delta, rel=1e-7)
        np.testing.assert_array_equal(back.data, expected.data)

    def test_files_join(self, stream, tmp_path):
        trace = stream[0]
        middle = trace.stats.starttime + 10
        paths = [tmp_path / "a.mseed", tmp_path / "b.mseed"]
        trace.slice(endtime=middle - trace.stats.delta).write(paths[0], "MSEED")
        trace.slice(starttime=middle).write(paths[1], "MSEED")
        (patch,) = seis.spool(paths).chunk(time=None)
        np.testing.assert_array_equal(patch.data[0], trace.data)

    @pytest.mark.parametrize(
        "changed", [{"encoding": "STEIM1"}, {"encoding": "STEIM2", "reclen": 4096}]
    )
    def test_files_of_other_settings_join(self, stream, tmp_path, changed):
        trace = stream[0].copy()
        trace.data = trace.data.astype("i4")
        middle = trace.stats.starttime + 10
        paths = [tmp_path / "a.mseed", tmp_path / "b.mseed"]
        before = trace.slice(endtime=middle - trace.stats.delta)
        before.write(paths[0], "MSEED", encoding="STEIM2", reclen=512)
        trace.slice(starttime=middle).write(paths[1], "MSEED", **changed)
        spool = seis.spool(paths)
        with pytest.raises(ValueError, match=r"mseed_.*update_attrs\(name=None\)"):
            spool.chunk(time=None)
        same = {"mseed_encoding": None, "mseed_record_length": None}
        (patch,) = seis.Spool(p.update_attrs(**same) for p in spool).chunk(time=None)
        np.testing.assert_array_equal(patch.data[0], trace.data)

    @pytest.mark.parametrize("rate", [(1, 3), (1, 60), (1000, 3)])
    def test_rates_of_no_decimal(self, stream, tmp_path, rate):
        """The step is the fraction that the rate stands for."""
        path, rate = tmp_path / "odd.mseed", Fraction(*rate)
        trace = stream[1].copy()
        trace.stats.sampling_rate = float(rate)
        trace.write(path, "MSEED", reclen=512)
        (patch,) = seis.spool(path)
        assert patch.get_coord("time").step_exact == 1 / rate
        (back,), (expected,) = patch.to_obspy(), obspy.read(path)
        assert abs(back.stats.endtime.ns - expected.stats.endtime.ns) <= 1000
        np.testing.assert_array_equal(back.data, expected.data)

    def test_samples_are_read_when_used(self, stream, tmp_path):
        path = tmp_path / "day.mseed"
        stream.write(path, "MSEED")
        patch = seis.spool(path)[0]
        assert not patch._raw.is_loaded
        part = patch.select(time=(0, 10), samples=True)
        assert part.data.shape == (2, 10)
        assert patch.load() is patch and patch._raw.is_loaded

    def test_wrong_files(self, tmp_path):
        with pytest.raises(FileNotFoundError) as error:
            seis.spool(tmp_path / "missing.mseed")
        assert error.value.filename.endswith("missing.mseed")
        with pytest.raises(ValueError, match="is a directory"):
            seis.spool(tmp_path)
        (tmp_path / "text.txt").write_text("not a waveform")
        with pytest.raises(se.FormatError, match=r"text\.txt.*seis\.read\(path\)"):
            seis.spool(tmp_path / "text.txt")


class TestSpoolOf:
    def test_objects(self, stream):
        patch = make_patch()
        spool = seis.Spool([patch])
        assert seis.spool(spool) is spool
        assert list(seis.spool(patch)) == [patch]
        assert len(seis.spool([patch, stream, spool])) == 1 + len(stream)
        assert len(seis.spool(stream[0])) == 1
        assert len(seis.spool([])) == 0
        for wrong in (3, b"x", [3]):
            with pytest.raises(TypeError, match="cannot make a spool"):
                seis.spool(wrong)
