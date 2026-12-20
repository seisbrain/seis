"""The spool of a directory, made from an index of its files."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest
from patch_helpers import START, make_patch

import seis
import seis.warnings as sw
from seis import pick

INDEX = ".dasrust_index.sqlite3"


def hour(n: int) -> np.datetime64:
    return START + np.timedelta64(n, "h")


def write(path, station: str, n: int) -> None:
    """A miniSEED file of a station in the hour n."""
    patch = make_patch(2000, [station], start=hour(n))
    data = np.random.default_rng(n).normal(size=(1, 2000)).astype(np.float32)
    data[:, 1000:1100] *= 20.0
    path.parent.mkdir(exist_ok=True)
    seis.Patch(data, whole(patch), patch.dims).write(path, "MSEED")


def whole(patch) -> dict:
    """The coordinates of a patch, as `seis.Patch` takes them."""
    return {name: (patch.coords.dim_map[name], c) for name, c in patch.coords.items()}


@pytest.fixture
def archive(tmp_path):
    """Three hours of two stations, a folder each."""
    folder = tmp_path / "archive"
    folder.mkdir()
    for n in range(3):
        for station in ("ANMO", "COLA"):
            write(folder / station / f"{n}.mseed", station, n)
    return folder


def starts(spool) -> list:
    return [patch.coords["time"].min() for patch in spool]


def gone(folder) -> None:
    """Take the files away, so that one that is opened is an error."""
    for path in folder.glob("*/*.mseed"):
        os.remove(path)


class TestIndex:
    def test_every_file_under_it(self, archive):
        spool = seis.spool(archive)
        assert len(spool) == 6 and spool.backend == "lazy"
        one = spool.select(station="COLA")
        assert starts(one) == [hour(0), hour(1), hour(2)]
        paths = sorted(archive.glob("COLA/*.mseed"))
        for patch, path in zip(one, paths, strict=True):
            (alone,) = seis.spool(path)
            np.testing.assert_array_equal(patch.data, alone.data)
            assert patch.coords == alone.coords
        assert (archive / INDEX).exists()
        assert len(seis.spool(str(archive))) == 6

    def test_a_selection_opens_no_file(self, archive):
        seis.spool(archive)
        gone(archive)
        spool = seis.spool(archive)
        assert len(spool) == 6
        assert len(spool.select(station="ANMO", time=(hour(1), None))) == 2
        with pytest.raises(FileNotFoundError, match=r"0\.mseed"):
            spool[0]

    def test_update(self, archive):
        """New, changed and removed files are seen then, not before."""
        spool = seis.spool(archive)
        write(archive / "ANMO" / "5.mseed", "ANMO", 5)
        os.remove(archive / "COLA" / "0.mseed")
        assert len(seis.spool(archive)) == 6
        now = spool.update()
        assert len(now) == len(seis.spool(archive)) == 6
        assert starts(now.select(station="COLA")) == [hour(1), hour(2)]
        assert starts(now.select(station="ANMO"))[-1] == hour(5)
        assert len(spool) == 6 and now.backend == "lazy"
        for made in (now.select(station="ANMO"), now.demean()):
            with pytest.raises(ValueError, match="update"):
                made.update()
        patches = seis.Spool([make_patch()])
        assert patches.update() == patches

    def test_files_left_out(self, archive):
        """One warning, when they are looked at."""
        (archive / "notes.txt").write_text("not a waveform")
        with pytest.warns(sw.FileSkippedWarning, match=r"1 file.*notes\.txt") as caught:
            spool = seis.spool(archive)
        assert len(caught) == 1 and caught[0].filename == __file__
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert len(seis.spool(archive)) == len(spool.update()) == 6

    def test_an_empty_directory(self, tmp_path):
        spool = seis.spool(tmp_path)
        assert len(spool) == 0 and len(spool.demean()) == 0
        assert len(spool.select(station="ANMO")) == 0
        with pytest.raises(FileNotFoundError):
            seis.spool(tmp_path / "missing")


class TestSteps:
    def test_files_are_opened_for_their_samples(self, archive):
        """Two tell what the index leaves out of the others, which are away."""
        spool = seis.spool(archive)
        first = [archive / station / "0.mseed" for station in ("ANMO", "COLA")]
        away = [p for p in sorted(archive.glob("*/*.mseed")) if p not in first]
        for path in away:
            path.rename(path.with_suffix(".away"))
        band = spool.detrend("time").pass_filter(time=(1.0, 10.0))
        assert len(band) == 6 and band.backend == "lazy"
        assert len(spool.chunk(time=None)) == 6
        with pytest.raises(OSError, match=r"2\.mseed"):
            band[5].load()
        for path in away:
            path.with_suffix(".away").rename(path)
        assert band.load() == seis.spool(first + away).detrend("time").pass_filter(
            time=(1.0, 10.0)
        )

    def test_a_file_changed_since(self, archive):
        spool = seis.spool(archive).demean()
        write(archive / "ANMO" / "2.mseed", "ANMO", 7)
        with pytest.raises(OSError, match=r"update\(\)"):
            spool.load()
        assert len(seis.spool(archive).update().demean().load()) == 6

    def test_steps_give_what_they_give_of_files(self, archive):
        files = seis.spool(sorted(archive.glob("*/*.mseed")))
        for spool in (files, seis.spool(archive).set_backend("numpy")):
            for station in ("ANMO", "COLA"):
                want = spool.select(station=station).detrend("time")
                band = seis.spool(archive).select(station=station).detrend("time")
                want = want.pass_filter(time=(1.0, 10.0))
                band = band.pass_filter(time=(1.0, 10.0))
                assert band == want and band[-1] == want[-1]
                assert band[1:] == want[1:] and band.load() == want.load()
                cut = {"time": (hour(1), None)}
                assert band.select(**cut) == want.select(**cut)
                assert band.select(time=(10, 20), samples=True)[0].shape == (1, 10)
                assert band.decimate(time=2) == want.decimate(time=2)

    def test_what_takes_the_spool(self, archive, tmp_path):
        files = seis.spool(sorted(archive.glob("*/*.mseed")))
        settings = {"sta": 0.1, "lta": 1.0}
        band = seis.spool(archive).select(station="ANMO").demean()
        want = files.select(station="ANMO").demean()
        found, expected = (
            pick.trigger(spool, "classic", **settings) for spool in (band, want)
        )
        assert len(found) and found["time"].equals(expected["time"])
        band.write(tmp_path / "out", "MSEED")
        band.write(tmp_path / "one.mseed", "MSEED")
        for path in (tmp_path / "out", tmp_path / "one.mseed"):
            back = seis.spool(path)
            assert len(back) == 3
            np.testing.assert_array_equal(back[2].data, want[2].data)

    def test_refusals(self, archive):
        """At the call, where the index tells."""
        spool = seis.spool(archive)
        with pytest.raises(ValueError, match=r"^patch 0: .*filter bounds"):
            spool.pass_filter(time=(1.0, 1e6))
        with pytest.raises(TypeError, match="depth"):
            spool.pass_filter(depth=(1.0, 2.0))
        with pytest.raises(ValueError, match="chunk the spool first"):
            spool.demean().chunk(time=None)

    def test_a_refusal_names_its_patch(self, archive):
        slow = make_patch(400, ["ZZZ"], start=hour(9), step=0.5)
        data = np.ones((1, 400), np.float32)
        seis.Patch(data, whole(slow), slow.dims).write(archive / "z.mseed", "MSEED")
        with pytest.raises(ValueError, match=r"^patch 6: .*filter bounds"):
            seis.spool(archive).pass_filter(time=(None, 10.0))

    def test_chunk(self, archive):
        """Files that follow one another join."""
        files = seis.spool(sorted(archive.glob("*/*.mseed")))
        assert seis.spool(archive).chunk(time=None) == files.chunk(time=None)
