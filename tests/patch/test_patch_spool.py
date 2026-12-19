"""`seis.Spool` and `seis.spool()`."""

from __future__ import annotations

import pickle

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
        assert list(pickle.loads(pickle.dumps(spool))) == list(spool)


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

    def test_samples_are_read_when_used(self, stream, tmp_path):
        path = tmp_path / "day.mseed"
        stream.write(path, "MSEED")
        patch = seis.spool(path)[0]
        assert not patch._raw.is_loaded
        part = patch.select(time=(0, 10), samples=True)
        assert part.data.shape == (2, 10)
        assert patch.load() is patch and patch._raw.is_loaded

    def test_wrong_files(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            seis.spool(tmp_path / "missing.mseed")
        with pytest.raises(ValueError, match="is a directory"):
            seis.spool(tmp_path)
        (tmp_path / "text.txt").write_text("not a waveform")
        with pytest.raises(se.FormatError, match=r"text\.txt"):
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
