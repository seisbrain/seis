"""Spools held in memory, and written to the files of a folder."""

from __future__ import annotations

import io
import os

import numpy as np
import pytest
from patch_helpers import START, make_patch

import seis
import seis.warnings as sw
from seis._patch import _write
from seis.core import _progress


def trace(station="A", hour=0, **attrs) -> seis.Patch:
    """One channel of a station, from an hour on, as integers."""
    like = make_patch(200, [station], start=START + np.timedelta64(hour, "h"))
    data = np.arange(200, dtype=np.int32)[None] + hour
    return seis.Patch(data, like.coords, like.dims, attrs)


def names(folder) -> list[str]:
    found = sorted(path for path in folder.rglob("*") if path.is_file())
    return [path.relative_to(folder).as_posix() for path in found]


def write(patches, folder, name=None, file_format="MSEED", **options) -> list[str]:
    """The files written of these patches."""
    seis.Spool(patches).write(folder, file_format, name=name, **options)
    return names(folder)


class TestFolder:
    def test_default_names(self, tmp_path):
        """The codes and the start, what one name has twice with a number."""
        patches = [trace("A"), trace("B", 2), trace("A")]
        assert write(patches, tmp_path) == [
            "IU.A.00.BHZ__2024-01-01T00-00-00.mseed",
            "IU.A.00.BHZ__2024-01-01T00-00-00_1.mseed",
            "IU.B.00.BHZ__2024-01-01T02-00-00.mseed",
        ]
        back = seis.spool(tmp_path / "IU.B.00.BHZ__2024-01-01T02-00-00.mseed")
        np.testing.assert_array_equal(back[0].data, patches[1].data)

    def test_a_code_not_shared_is_left_out(self, tmp_path):
        patch = make_patch()  # (three stations)
        data = seis.Patch(patch.data.astype("f4"), patch.coords, patch.dims)
        (name,) = write([data], tmp_path)
        assert name.startswith("IU..00.BHZ__")

    def test_nothing_known(self, tmp_path):
        """No name starts with a dot, which hides a file."""
        time = seis.get_coord(start=START, step=0.01, shape=50)
        bare = seis.Patch(np.zeros(50, "f4"), {"time": time}, "time")
        bare = bare.update_attrs(seed_channel="BHZ")
        assert write([bare], tmp_path, name=None) == ["BHZ__2024-01-01T00-00-00.mseed"]

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("{station}/{time_min:%Y.%j}", ["A/2024.001", "B/2024.001"]),
            ("{time_max:%H%M%S}_{index:03d}.ms", ["000001_000.ms", "010001_001.ms"]),
            ("x.mseed", ["x.mseed", "x_1.mseed"]),
            ("{data_type}{run}", ["v1", "v2"]),
            ("{tag}-{index}", ["a_b-0", "-1"]),
            (lambda patch: f"{patch.attrs['run']}.ms", ["1.ms", "2.ms"]),
        ],
    )
    def test_names(self, tmp_path, name, expected):
        patches = [
            trace("A", run=1, data_type="v", tag="a/b"),
            trace("B", 1, run=2, data_type="v"),
        ]
        # (the folder is made)
        assert sorted(write(patches, tmp_path / "out", name)) == sorted(expected)

    @pytest.mark.parametrize(
        ("name", "error", "match"),
        [
            ("{sation}", ValueError, r"'sation' is none of the fields .*station"),
            ("{}", ValueError, "is none of the fields"),
            ("{station.__class__}", ValueError, "is none of the fields"),
            ("../{index}", ValueError, "leaves the folder"),
            ("/tmp/{index}", ValueError, "leaves the folder"),
            ("{station}/", ValueError, "names no file"),
            ("", ValueError, "names no file"),
            ("{network:d}", ValueError, "format code"),
            (3, TypeError, "neither a format nor a function"),
            (lambda patch: None, TypeError, "gave None"),
        ],
    )
    def test_names_refused(self, tmp_path, name, error, match):
        with pytest.raises(error, match=match):
            write([trace()], tmp_path / "out", name)
        assert not (tmp_path / "out").exists()

    def test_nothing_is_written_over(self, tmp_path):
        write([trace()], tmp_path, "{station}.ms")
        with pytest.raises(FileExistsError, match="1 of the 2 files are there"):
            write([trace("B"), trace("A")], tmp_path, "{station}.ms")
        assert names(tmp_path) == ["A.ms"]

    def test_one_spelling_of_a_name(self, tmp_path):
        spelled = iter(["a/x", "./a//x", "a/X"])
        patches = [trace("A"), trace("B"), trace("C")]
        out = write(patches, tmp_path, lambda _: next(spelled))
        assert sorted(out) == ["a/X_2", "a/x", "a/x_1"]

    def test_a_file_is_no_folder(self, tmp_path):
        names_ = iter(["x", "x/y"])
        with pytest.raises(ValueError, match="x would be a file and a folder"):
            write([trace("A"), trace("B")], tmp_path, lambda _: next(names_))
        assert names(tmp_path) == []

    def test_a_name_taken_meanwhile(self, tmp_path, monkeypatch):
        """By another program, after the names were compared with the folder."""
        taken = tmp_path / "A"
        batches = _write._batches
        monkeypatch.setattr(
            _write, "_batches", lambda n: taken.write_text("x") and batches(n)
        )
        with pytest.raises(FileExistsError, match="A is there"):
            write([trace("A")], tmp_path, "{station}")
        assert taken.read_text() == "x"

    def test_a_spectrum_is_left_out(self, tmp_path):
        """No file holds it, and it does not keep the others."""
        patches = [trace("A"), trace("B").dft("time")]
        with pytest.warns(sw.PatchSkippedWarning, match=r"1 patch.* patch 1 \("):
            assert write(patches, tmp_path) == [
                "IU.A.00.BHZ__2024-01-01T00-00-00.mseed"
            ]

    def test_no_file_of_a_patch_left_out(self, tmp_path):
        """Nor of its first channels, where a later one is refused."""
        pair = make_patch(stations=["A", "TOOLONGNAME"])
        none = make_patch().select(channel=(0, 0), samples=True)
        for patches in ([pair], [none]):
            with pytest.raises(ValueError, match=r"^patch 0: "):
                write(patches, tmp_path, file_format="SAC", round_samples=True)
            assert names(tmp_path) == []

    def test_what_fails_is_left_out(self, tmp_path):
        """A file gone, and samples the format does not hold."""
        (tmp_path / "in").mkdir()
        for station in "ABC":
            write([trace(station)], tmp_path / "in", "{station}")
        files = seis.spool([tmp_path / "in" / name for name in "ABC"])
        odd = seis.Patch(np.zeros((1, 200)) + 0j, trace("D").coords, trace().dims)
        os.remove(tmp_path / "in" / "B")
        with pytest.warns(sw.PatchSkippedWarning) as caught:
            out = write([*files, odd], tmp_path / "out", "{station}")
        assert out == ["A", "C"]
        (warning,) = caught
        text = str(warning.message)
        assert text.startswith("2 patch(es) not written") and "patch 1 (" in text
        assert "patch 3 (" in text and warning.filename == __file__

    def test_the_home_folder(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        seis.Spool([trace()]).write("~/one.mseed", "MSEED")
        seis.Spool([trace()]).write("~/out", "MSEED", name="{station}")
        (tmp_path / "there").mkdir()
        seis.Spool([trace()]).write("~/there", "MSEED", name="{station}")
        assert names(tmp_path) == ["one.mseed", "out/A", "there/A"]

    def test_all_fail(self, tmp_path):
        odd = seis.Patch(np.zeros((1, 200)) + 0j, trace().coords, trace().dims)
        with pytest.raises((TypeError, ValueError), match=r"^patch 0: "):
            write([odd, odd], tmp_path)

    def test_sac_has_a_file_for_each_channel(self, tmp_path):
        patch = make_patch()
        whole = seis.Patch(patch.data.astype("f4"), patch.coords, patch.dims)
        again = whole.update_attrs(run=2)
        out = write([whole, again], tmp_path / "out", None, "SAC")
        assert len(out) == 4 and len([name for name in out if "_1.sac" in name]) == 2
        assert all(name.startswith("IU.") for name in out)
        for row, station in enumerate(patch.get_array("station").to_pylist()):
            (path,) = (tmp_path / "out").glob(f"IU.{station}.*00.sac")
            np.testing.assert_array_equal(seis.spool(path)[0].data[0], whole.data[row])

    def test_one_file(self, tmp_path):
        """A path that is no folder holds every patch."""
        path = tmp_path / "all.mseed"
        for _ in range(2):  # (one that is there is replaced)
            seis.Spool([trace("A"), trace("B")]).write(path, "MSEED")
        assert len(seis.spool(path)) >= 1 and names(tmp_path) == ["all.mseed"]

    def test_an_empty_spool(self, tmp_path):
        assert write([], tmp_path / "out", "{index}") == []
        assert (tmp_path / "out").is_dir()


def test_batches_fit_the_memory(monkeypatch):
    """As many as there is room for, and one that has none by itself."""
    monkeypatch.setattr(_write._bindings, "free_memory", lambda: 200)
    batches = list(_write._batches([40, 40, 40, 500, 10, 95, 1]))
    assert [list(batch) for batch in batches] == [[0, 1], [2], [3], [4], [5, 6]]


class TestLoad:
    def test_samples_are_held(self, tmp_path):
        write([trace("A"), trace("B")], tmp_path, "{station}")
        files = seis.spool([tmp_path / "A", tmp_path / "B"])
        assert not files[0]._raw.is_loaded
        held = files.load()
        assert all(patch._raw.is_loaded for patch in held)
        assert files[1].load().data.sum() == trace().data.sum()
        files = seis.spool([tmp_path / "A", tmp_path / "B"])
        for station in "AB":
            os.remove(tmp_path / station)
        assert held[0].data.sum() == trace().data.sum()
        with pytest.raises(ValueError, match=r"^patch 0: .*A changed after"):
            files.load()

    def test_more_than_the_memory(self, tmp_path, monkeypatch):
        write([trace("A")], tmp_path, "{station}")
        files = seis.spool(tmp_path / "A")
        monkeypatch.setattr(_write._bindings, "free_memory", lambda: 100)
        for obj in (files, files[0]):
            with pytest.raises(MemoryError, match=r"take 0\.0 GB and 0\.0 GB"):
                obj.load()
        assert seis.Spool([trace()]).load()[0] == trace()  # (held already)

    def test_free_memory(self):
        free = _write._bindings.free_memory()
        assert 10**6 < free < 10**15


class TestProgress:
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    @pytest.mark.parametrize(
        ("stream", "after", "shown"),
        [
            (Terminal, 0.0, "\r5 of 10 patches written (50 %)\n"),
            (Terminal, 60.0, ""),
            (io.StringIO, 0.0, ""),
        ],
    )
    def test_shown_to_who_waits(self, monkeypatch, stream, after, shown):
        stderr = stream()
        monkeypatch.setattr(_progress.sys, "stderr", stderr)
        monkeypatch.setattr(_progress, "_AFTER", after)
        with _progress.Progress(10, "patches written") as progress:
            progress.update(5)
        assert stderr.getvalue() == shown
