"""The spool of a directory, made from an index of its files."""

from __future__ import annotations

import os
import warnings

import numpy as np
import obspy
import pytest
from patch_helpers import START, make_patch

import seis
import seis.warnings as sw
from seis import pick

INDEX = ".dasrust_index.sqlite3"
DEFAULT = "{network}.{station}.{location}.{channel}__{time_min:%Y-%m-%dT%H-%M-%S}"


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


def by_time(folder) -> list:
    """The files in the order of a directory's patches."""
    return sorted(folder.glob("*/*.mseed"), key=lambda path: (path.name, path))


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

    def test_a_folder_that_cannot_be_written(self, archive, tmp_path, monkeypatch):
        """Its index is kept in the user's cache."""
        for name in ("HOME", "XDG_CACHE_HOME"):
            monkeypatch.setenv(name, str(tmp_path / "home"))
        expected = seis.spool(by_time(archive)).load()
        archive.chmod(0o555)
        try:
            if os.access(archive, os.W_OK):
                pytest.skip("this system or user writes it all the same")
            assert seis.spool(archive).load() == expected
            assert not (archive / INDEX).exists()
            gone(archive)
            assert len(seis.spool(archive)) == 6
        finally:
            archive.chmod(0o755)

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

    def test_update_of_what_was_made_of_it(self, archive):
        """Refused, or it would be without the new file and say nothing."""
        spool = seis.spool(archive)
        write(archive / "ANMO" / "5.mseed", "ANMO", 5)
        for made in (
            spool.select(station="ANMO"),
            spool[:3],
            spool.chunk(time=None),
            spool.select(time=(hour(1), None)).chunk(time=None),
            spool.demean(),
            spool.set_backend("numpy").demean(),
            spool.load(),
        ):
            for each in (made, made.set_backend("numpy")):
                with pytest.raises(ValueError, match="update that of the directory"):
                    each.update()
        now = spool.set_backend("numpy").update()
        assert len(now) == 7 and now.backend == "numpy"

    def test_update_of_other_spools(self, archive):
        """As they are, whatever waits on their patches and in any order."""
        patch, path = make_patch(), archive / "ANMO" / "0.mseed"
        (waiting,) = seis.Spool([patch]).demean()
        for spool in (
            seis.Spool([patch, waiting]),
            seis.Spool([waiting, patch]),
            seis.Spool([patch]).select(network="*"),
            seis.spool(path),
            seis.spool(path)[:1].demean(),
        ):
            assert spool.update() == spool

    def test_files_left_out(self, archive):
        """One warning, when they are looked at."""
        (archive / "notes.txt").write_text("not a waveform")
        with pytest.warns(sw.FileSkippedWarning, match=r"1 file.*notes\.txt") as caught:
            spool = seis.spool(archive)
        assert len(caught) == 1 and caught[0].filename == __file__
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert len(seis.spool(archive)) == len(spool.update()) == 6

    def test_a_log_beside_waveforms(self, archive):
        """Records at 0 Hz are no reason to list their file."""
        path = archive / "ANMO" / "0.mseed"
        seis.spool(path)[0].write(path, "MSEED", record_length=512)
        waves = path.read_bytes()
        log = bytearray(waves[:512])
        log[15:18], log[32:36] = b"LOG", bytes(4)  # (the channel and the rate)
        path.write_bytes(waves + log)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            spool = seis.spool(archive)
        assert len(spool) == 6 and "LOG" not in spool.get_channels()["channel"].values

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
        away = [p for p in by_time(archive) if p not in first]
        for path in away:
            path.rename(path.with_suffix(".away"))
        band = spool.detrend("time").pass_filter(time=(1.0, 10.0))
        assert len(band) == 6 and band.backend == "lazy"
        assert len(spool.chunk(time=None)) == 6
        with pytest.raises(ValueError, match=r"2\.mseed is gone .*update\(\)"):
            band[5].load()
        for path in away:
            path.with_suffix(".away").rename(path)
        assert band.load() == seis.spool(first + away).detrend("time").pass_filter(
            time=(1.0, 10.0)
        )

    def test_a_file_changed_since(self, archive):
        spool = seis.spool(archive).demean()
        write(archive / "ANMO" / "2.mseed", "ANMO", 7)
        with pytest.raises(ValueError, match=r"^patch 4: .*update\(\)"):
            spool.load()
        assert len(seis.spool(archive).update().demean().load()) == 6

    def test_steps_give_what_they_give_of_files(self, archive):
        files = seis.spool(by_time(archive))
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
        files = seis.spool(by_time(archive))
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
        files = seis.spool(by_time(archive))
        assert seis.spool(archive).chunk(time=None) == files.chunk(time=None)


class TestOpenings:
    """Fifty files of three channels of two stations that follow one another.
    What asks for no samples opens the first file of each set of stations, so
    the others are taken away for it."""

    @pytest.fixture(params=[False, True], ids=["alike", "a station is missing"])
    def days(self, request, tmp_path):
        """The folder, the files to keep, and the responses."""
        folder = tmp_path / "days"
        folder.mkdir()
        rng = np.random.default_rng(0)
        start = obspy.UTCDateTime(2009, 8, 24)
        for n in range(50):
            alone = request.param and n % 10 == 9
            header = {"network": "BW", "sampling_rate": 100.0}
            header["starttime"] = start + 2 * n
            traces = [
                obspy.Trace(
                    rng.integers(-999, 999, 200, dtype=np.int32),
                    {**header, "station": station, "channel": f"EH{c}"},
                )
                for station in (["RJOB"] if alone else ["RJOB", "RJOC"])
                for c in "ENZ"
            ]
            obspy.Stream(traces).write(folder / f"{n:02d}.mseed", "MSEED")
        inventory = obspy.read_inventory().select(network="BW", station="RJOB")
        for epoch in list(inventory[0]):
            other = epoch.copy()
            other.code = "RJOC"
            inventory[0].stations.append(other)
        return folder, [0, 9] if request.param else [0], inventory

    def test_one_for_each_set_of_channels(self, days, tmp_path):
        folder, kept, inventory = days
        spool = seis.spool(folder)
        away = [p for p in folder.glob("*.mseed") if int(p.stem) not in kept]
        for path in away:
            path.rename(path.with_suffix(".away"))
        found = {
            "select": spool.select(station="RJOC"),
            "chunk": spool.chunk(time=None),
            "lengths": spool.chunk(time=10, overlap=1),
            "steps": spool.detrend("time").remove_response(inventory),
        }
        channels, gaps = spool.get_channels(), spool.get_gaps()
        with pytest.warns(sw.PatchSkippedWarning, match="could not be|left out"):
            spool.write(tmp_path / "out", "MSEED", name=DEFAULT + ".mseed")
        for path in away:
            path.with_suffix(".away").rename(path)

        assert len(spool) == 150
        records = channels.sort_values("seed_id")["n_records"]
        assert list(records) == [50] * 3 + [55 - 5 * len(kept)] * 3
        assert len(gaps) == (0 if len(kept) == 1 else 12)
        written = sorted(path.name for path in (tmp_path / "out").iterdir())
        assert len(written) == 3 * len(kept)
        assert written[0].startswith("BW.")
        files = seis.spool(sorted(folder.glob("*.mseed")))
        assert found["select"].load() == files.select(station="RJOC").load()
        assert found["chunk"].load() == files.chunk(time=None).load()
        assert found["lengths"].load() == files.chunk(time=10, overlap=1).load()
        steps = files.detrend("time").remove_response(inventory)
        for one, other in zip(found["steps"].load(), steps, strict=True):
            np.testing.assert_array_equal(one.data, other.data)
            assert one.coords == other.coords
