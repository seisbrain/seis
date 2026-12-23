"""Patches and spools written to miniSEED and SAC files."""

from __future__ import annotations

import numpy as np
import obspy
import pytest
from patch_helpers import START, make_patch, numbered

import seis

CODES = ("network", "station", "location", "channel")


def whole(**kwargs) -> seis.Patch:
    """Two stations of whole numbers, as int32."""
    patch = make_patch(**kwargs)
    return seis.Patch(
        patch.data.astype("i4"), patch.coords, patch.dims, dict(patch.attrs)
    )


def assert_holds(path, patch):
    """ObsPy finds the samples, times and codes of the patch."""
    expected = patch.to_obspy().sort()
    found = obspy.read(path).sort()
    assert len(found) == len(expected)
    for a, b in zip(found, expected, strict=True):
        assert a.id == b.id and a.stats.starttime == b.stats.starttime
        assert a.stats.sampling_rate == b.stats.sampling_rate
        np.testing.assert_array_equal(a.data, b.data)


class TestMseed:
    @pytest.mark.parametrize("make", [make_patch, whole])
    def test_there_and_back(self, tmp_path, make):
        path, patch = tmp_path / "a.mseed", make()
        assert patch.write(path, "MSEED") is None
        assert_holds(path, patch)
        (back,) = seis.spool(path)
        np.testing.assert_array_equal(back.data, patch.data)
        assert back.dtype == patch.dtype
        for name in ("time", *CODES):
            assert back.coords[name] == patch.coords[name]

    @pytest.mark.parametrize(
        ("options", "encoding", "length"),
        [
            ({}, "STEIM2", 4096),
            ({"encoding": "STEIM1", "record_length": 512}, "STEIM1", 512),
            ({"encoding": "INT32"}, "INT32", 4096),
        ],
    )
    def test_options(self, tmp_path, options, encoding, length):
        path, patch = tmp_path / "a.mseed", whole()
        patch.write(str(path), "mseed", **options)
        assert_holds(path, patch)
        stats = obspy.read(path)[0].stats.mseed
        assert (stats.encoding, stats.record_length) == (encoding, length)

    def test_version_3(self, tmp_path):
        """Holds nanoseconds, where version 2 holds microseconds."""
        path = tmp_path / "a.mseed"
        patch = whole(start=START + np.timedelta64(1, "ns"))
        for version in (3, "3"):
            patch.write(path, "MSEED", version, publication_version=4)
            (back,) = seis.spool(path)
            assert back.coords["time"] == patch.coords["time"]
            assert back.attrs["mseed_publication_version"] == 4
        patch.write(path, "MSEED")
        assert seis.spool(path)[0].coords["time"] == whole().coords["time"]

    def test_a_clock_that_drifted(self, tmp_path):
        """30 parts in a million slow: a fifth of a sample after a minute."""
        path, patch = tmp_path / "a.mseed", whole(n=40_000, step=0.0100003)
        times = patch.get_array("time")
        for version, off in ((2, 0.2), (3, 0.01)):
            patch.write(path, "MSEED", version)
            (back,) = seis.spool(path)
            np.testing.assert_array_equal(back.data, patch.data)
            late = np.abs(back.get_array("time") - times).max()
            assert late <= off * np.timedelta64(10, "ms")

    def test_records_that_touch_late(self, tmp_path):
        """A tenth of a sample: read back, the later one would be early."""
        path = tmp_path / "a.mseed"
        late = START + np.timedelta64(1_001, "ms")
        spool = seis.Spool([whole(), whole(start=late)])
        with pytest.raises(ValueError, match="round_times"):
            spool.write(path, "MSEED")
        assert not path.exists()
        spool.write(path, "MSEED", round_times=True)
        assert [patch.shape for patch in seis.spool(path)] == [(2, 200)]

    def test_blank_codes(self, tmp_path):
        """Read back by seis as by ObsPy."""
        patch = make_patch(stations=["ANMO"])
        time = {"time": patch.coords["time"]}
        bare = seis.Patch(patch.data[0], time, "time", {"channel": "BHZ"})
        bare.write(tmp_path / "a.mseed", "MSEED")
        assert_holds(tmp_path / "a.mseed", bare)
        (back,) = seis.spool(tmp_path / "a.mseed")
        np.testing.assert_array_equal(back.data, patch.data)

    @pytest.mark.parametrize("channel", ["Z", "HZ"])
    def test_short_channel_codes(self, tmp_path, channel):
        trace = obspy.Trace(np.arange(100, dtype="i4"), {"channel": channel})
        patch = seis.Patch.from_obspy(trace)
        for version in (2, 3):
            patch.write(tmp_path / "a.mseed", "MSEED", version)
            (back,) = seis.spool(tmp_path / "a.mseed")
            assert back.get_array("channel").to_pylist() == [channel]
            if version == 2:  # (ObsPy reads no other)
                (trace,) = obspy.read(tmp_path / "a.mseed")
                assert trace.stats.channel == channel

    def test_the_home_folder(self, tmp_path, monkeypatch):
        """`~` is it, as for `seis.spool`."""
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        make_patch().write("~/a.mseed", "MSEED")
        seis.Spool([make_patch()]).write("~/b.mseed", "MSEED")
        assert len(seis.spool(["~/a.mseed", "~/b.mseed"])) == 2

    def test_a_spool(self, tmp_path):
        first, later = whole(), whole(start=START + np.timedelta64(1, "h"))
        seis.Spool([first, later]).write(tmp_path / "a.mseed", "MSEED")
        spool = seis.spool(tmp_path / "a.mseed")
        assert [p.coords["time"] for p in spool] == [
            p.coords["time"] for p in (first, later)
        ]
        # over the file it reads
        spool.select(station="ANMO").write(tmp_path / "a.mseed", "MSEED")
        back = seis.spool(tmp_path / "a.mseed")
        assert [p.shape for p in back] == [(1, 100)] * 2
        np.testing.assert_array_equal(back[1].data, later.data[:1])


class TestSac:
    def test_there_and_back(self, tmp_path):
        path, patch = tmp_path / "a.sac", make_patch(stations=["ANMO"])
        patch.write(path, "SAC")
        assert_holds(path, patch)
        (back,) = seis.spool(path)
        np.testing.assert_array_equal(back.data.squeeze(), patch.data[0])

    @pytest.mark.parametrize("channel", ["", "Z", "HZ"])
    def test_short_channel_codes(self, tmp_path, channel):
        header = {"station": "AAA", "channel": channel} if channel else {}
        trace = obspy.Trace(np.arange(100, dtype="f4"), header)
        seis.Patch.from_obspy(trace).write(tmp_path / "a.sac", "SAC")
        seis.spool(tmp_path / "a.sac")[0].write(tmp_path / "b.sac", "SAC")
        for name in "ab":
            (read,) = obspy.read(tmp_path / f"{name}.sac")
            assert read.id == trace.id
            np.testing.assert_array_equal(read.data, trace.data)

    def test_a_folder(self, tmp_path):
        """A file for each channel; a folder that is not there is made."""
        patch = make_patch()
        for folder in (tmp_path, tmp_path / "new" / "folder"):
            patch.write(folder, "SAC")
            names = [f"IU.{station}.00.BHZ.sac" for station in ("ANMO", "COLA")]
            assert sorted(path.name for path in folder.iterdir()) == names
            assert_holds(folder / "*.sac", patch)

    def test_rounding(self, tmp_path):
        path, patch = tmp_path / "a.sac", make_patch(stations=["ANMO"])
        patch = patch.pass_filter(time=(1.0, 10.0))
        double = seis.Patch(patch.data.astype("f8") / 3, patch.coords, patch.dims, {})
        with pytest.raises(ValueError, match="float32"):
            double.write(path, "SAC")
        double.write(path, "SAC", 7, round_samples=True)
        (back,) = seis.spool(path)
        np.testing.assert_allclose(back.data.squeeze(), double.data[0], rtol=1e-6)


class TestRefusals:
    def test_formats_and_options(self, tmp_path):
        path, patch = tmp_path / "a.mseed", whole()
        with pytest.raises(ValueError, match="file_format: 'SEGY' is not one of MSEED"):
            patch.write(path, "SEGY")
        with pytest.raises(TypeError, match="reclen"):
            patch.write(path, "MSEED", reclen=512)
        with pytest.raises(TypeError, match="encoding"):
            patch.write(path, "SAC", encoding="STEIM1")
        for wrong in (
            {"encoding": "STEIM3"},
            {"record_length": 500},
            {"record_length": -1},
            {"publication_version": 256},
            {"file_version": 4},
            {"file_version": 300},
            {"file_version": "two"},
            {"file_version": 2.5},
        ):
            with pytest.raises(
                ValueError, match="|".join([*wrong, "version", "record"])
            ):
                patch.write(path, "MSEED", **wrong)
        assert not path.exists()

    def test_what_a_file_does_not_hold(self, tmp_path):
        with pytest.raises(ValueError, match="patch has 2; give a folder"):
            make_patch().write(tmp_path / "a.sac", "SAC")
        with pytest.raises(ValueError, match="TOOLONG"):
            make_patch(stations=["TOOLONG"]).write(tmp_path / "a.mseed", "MSEED")
        with pytest.raises(FileNotFoundError):
            make_patch().write(tmp_path / "missing" / "a.mseed", "MSEED")
        # (miniSEED refuses a channel without a code)
        data, time = np.ones(100, "f4"), make_patch().coords["time"]
        nameless = seis.Patch(data, {"time": time}, "time")
        nameless.write(tmp_path / "a.sac", "SAC")
        (tmp_path / "a.sac").unlink()
        # in seis's names
        with pytest.raises(ValueError, match="no code names its file; give the path"):
            nameless.write(tmp_path, "SAC")
        far = np.array([[0, 2**31 - 1, -(2**31)] * 10], dtype="i4")
        jumps = make_patch(30, ["ANMO"])
        jumps = seis.Patch(far, jumps.coords, jumps.dims)
        with pytest.raises(ValueError, match='; encoding="INT32" holds it, as does no'):
            jumps.write(tmp_path / "a", "MSEED", encoding="STEIM2")
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize("file_format", ["MSEED", "SAC"])
    def test_channels_without_ids(self, tmp_path, file_format):
        """Refused with what is missing, also in a spool, and no file is made."""
        patch = numbered(make_patch(stations=["ANMO"]))
        match = r"\(channel, time\).*channels with SEED ids.*from_timeseries\(\)"
        for held in (patch, seis.Spool([patch])):
            with pytest.raises(ValueError, match=match):
                held.write(tmp_path / "a", file_format)
        assert not [path for path in tmp_path.rglob("*") if path.is_file()]
