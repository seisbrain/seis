"""Spools held in memory, and written to the files of a folder."""

from __future__ import annotations

import ctypes
import gc
import io
import os
from types import SimpleNamespace

import numpy as np
import pytest
from patch_helpers import START, make_patch

import seis
import seis.warnings as sw
from seis._patch import _memory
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

    def test_a_patch_of_times_alone(self, tmp_path):
        """One channel, whose codes are attrs."""
        patch = trace()
        attrs = {"station": "A", "channel": "BHZ"}
        one = seis.Patch(patch.data[0], {"time": patch.coords["time"]}, "time", attrs)
        (name,) = write([one], tmp_path, file_format="SAC")
        (back,) = seis.spool(tmp_path / name)
        np.testing.assert_array_equal(back.data.ravel(), one.data)

    def test_a_code_not_shared_is_left_out(self, tmp_path):
        patch = make_patch()  # (three stations)
        data = seis.Patch(patch.data.astype("f4"), patch.coords, patch.dims)
        (name,) = write([data], tmp_path)
        assert name.startswith("IU..00.BHZ__")

    def test_nothing_known(self, tmp_path):
        """No name starts with a dot, which hides a file."""
        time = seis.get_coord(start=START, step=0.01, shape=50)
        bare = seis.Patch(np.zeros(50, "f4"), {"time": time}, "time")
        bare = bare.update_attrs(channel="BHZ")
        assert write([bare], tmp_path, name=None) == ["BHZ__2024-01-01T00-00-00.mseed"]

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("{station}/{time_min:%Y.%j}", ["A/2024.001", "B/2024.001"]),
            ("{time_max:%H%M%S}_{index:03d}.ms", ["000001_000.ms", "010001_001.ms"]),
            ("x.mseed", ["x.mseed", "x_1.mseed"]),
            ("{data_type}{run}", ["v1", "v2"]),
            ("{tag}-{index}", ["a_b-0", "-1"]),
            ("{made:%Y}-{made}", ["-", "2020-2020-02-03T04-05-06"]),
            (lambda patch: f"{patch.attrs['run']}.ms", ["1.ms", "2.ms"]),
        ],
    )
    def test_names(self, tmp_path, name, expected):
        patches = [
            trace("A", run=1, data_type="v", tag="a/b"),
            trace(
                "B", 1, run=2, data_type="v", made=np.datetime64("2020-02-03T04:05:06")
            ),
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
        batches = _memory.batches
        monkeypatch.setattr(
            _memory, "batches", lambda n: taken.write_text("x") and batches(n)
        )
        with pytest.raises(FileExistsError, match="A is there"):
            write([trace("A")], tmp_path, "{station}")
        assert taken.read_text() == "x"

    @pytest.mark.parametrize(
        ("file_format", "options", "match"),
        [
            ("MSEED", {"record_length": 1000}, "not a power of two"),
            ("MSEED", {"file_version": 7}, "version"),
            ("SAC", {"file_version": 5}, "version"),
        ],
    )
    def test_options_no_file_has(self, tmp_path, file_format, options, match):
        """Refused before a patch is read or the folder made."""
        with pytest.raises(ValueError, match=match) as refused:
            write([trace()], tmp_path / "out", None, file_format, **options)
        assert "patch 0" not in str(refused.value) and names(tmp_path) == []
        assert not (tmp_path / "out").exists()

    def test_no_samples_are_held(self, tmp_path):
        """A spool of files keeps none of what it has read."""
        write([trace("A"), trace("B")], tmp_path, "{station}")
        files = seis.spool([tmp_path / "A", tmp_path / "B"])
        members = list(files)
        files.write(tmp_path / "out", "MSEED", name="{index}")
        assert names(tmp_path / "out") == ["0", "1"]
        assert not any(patch._raw.is_loaded for patch in [*files, *members])

    @pytest.mark.skipif(
        not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a user's rights"
    )
    def test_the_disk_refuses(self, tmp_path):
        """The file is named, also by one whose name is too long."""
        with pytest.raises(OSError, match=r"x{300}"):
            write([trace()], tmp_path, "x" * 300)
        tmp_path.chmod(0o500)
        try:
            with pytest.raises(OSError, match=r"A\.ms: Permission denied"):
                write([trace()], tmp_path, "A.ms")
        finally:
            tmp_path.chmod(0o700)

    def test_a_spectrum_is_left_out(self, tmp_path):
        """No file holds it, and it does not keep the others."""
        patches = [trace("A"), trace("B").dft("time")]
        with pytest.warns(sw.FileSkippedWarning, match=r"1 patch.* patch 1: "):
            assert write(patches, tmp_path) == [
                "IU.A.00.BHZ__2024-01-01T00-00-00.mseed"
            ]

    def test_no_file_of_a_patch_left_out(self, tmp_path):
        """Nor of its first channels, where a later one is refused."""
        pair = make_patch(stations=["A", "TOOLONGNAME"])
        none = make_patch().select(seed_id=(0, 0), samples=True)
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
        with pytest.warns(sw.FileSkippedWarning) as caught:
            out = write([*files, odd], tmp_path / "out", "{station}")
        assert out == ["A", "C"]
        (warning,) = caught
        text = str(warning.message)
        assert text.startswith("2 patch(es) not written") and "patch 1: " in text
        assert "patch 3: " in text and warning.filename == __file__

    def test_a_file_gone_from_a_directory(self, tmp_path):
        """Here the row of the first file does not tell its patch."""
        (tmp_path / "in").mkdir()
        for station in "ABC":
            write([trace(station)], tmp_path / "in", "{station}.mseed")
        spool = seis.spool(tmp_path / "in")
        os.remove(tmp_path / "in" / "A.mseed")
        with pytest.warns(sw.FileSkippedWarning, match=r"1 patch.*: patch 0: .*A\."):
            spool.write(tmp_path / "out", "MSEED", name="{station}")
        assert names(tmp_path / "out") == ["B", "C"]

    def test_a_function_that_reads_the_samples(self, tmp_path):
        """They are let go before the next patch is named."""
        held = []

        def name(patch):
            patches = [p for p in gc.get_objects() if type(p) is seis.Patch]
            held.append(sum(p._raw.is_loaded for p in patches))
            return f"{patch.data.max():.0f}_{len(held)}"

        spool = seis.Spool([trace("A"), trace("B"), trace("C")]).demean()
        spool.write(tmp_path / "out", "MSEED", name=name)
        assert len(names(tmp_path / "out")) == 3 and len(set(held)) == 1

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
        for row, station in enumerate(patch.get_array("station").tolist()):
            (path,) = (tmp_path / "out").glob(f"IU.{station}.*00.sac")
            np.testing.assert_array_equal(seis.spool(path)[0].data[0], whole.data[row])

    def test_one_file(self, tmp_path):
        """A path that is no folder holds every patch."""
        path = tmp_path / "all.mseed"
        for _ in range(2):  # (one that is there is replaced)
            seis.Spool([trace("A"), trace("B")]).write(path, "MSEED")
        assert len(seis.spool(path)) >= 1 and names(tmp_path) == ["all.mseed"]

    @pytest.mark.parametrize("there", [False, True])
    def test_a_folder_without_names(self, tmp_path, there):
        """A path without an extension is a folder, there or not, but for a
        file that has no extension either."""
        folder = tmp_path / "days"
        if there:
            folder.mkdir()
        spool = seis.Spool([trace("A"), trace("B"), trace("C")])
        spool.write(folder, "MSEED")
        assert len(names(folder)) == 3
        file = tmp_path / "file"
        file.touch()
        spool.write(file, "MSEED")
        assert file.is_file() and len(seis.spool(file).get_channels()) == 3

    def test_an_empty_spool(self, tmp_path):
        assert write([], tmp_path / "out", "{index}") == []
        assert (tmp_path / "out").is_dir()


class TestInsideTheArchive:
    """What is made of a directory's patches is not written into it (#171)."""

    @pytest.fixture
    def archive(self, tmp_path):
        folder = tmp_path / "archive"
        write([trace("A"), trace("A", 1), trace("B")], folder)
        return folder

    @pytest.mark.parametrize(
        "made",
        [
            lambda spool: spool,
            lambda spool: spool.select(station="A"),
            lambda spool: spool[:2],
            lambda spool: spool.detrend("time"),
            lambda spool: spool.chunk(time=1),
            lambda spool: spool.update().set_backend("numpy").load(),
        ],
    )
    @pytest.mark.parametrize(
        ("into", "name"),
        [
            ("archive/new", None),
            ("archive", "new/{index}.mseed"),
            (".", "archive/new/{index}.mseed"),
            ("archive/new.mseed", None),
        ],
    )
    def test_refused(self, archive, made, into, name):
        """By any way there, with both named and nothing written."""
        spool = made(seis.spool(archive))
        before = names(archive.parent)
        with pytest.raises(ValueError, match="opened from") as refused:
            spool.write(archive.parent / into, "MSEED", name=name)
        assert str(archive) in str(refused.value)
        assert str(archive / "new") in str(refused.value) or into == "archive"
        assert names(archive.parent) == before
        assert not (archive / "new").exists()

    def test_other_spellings(self, archive, monkeypatch):
        """A directory opened by a relative path."""
        monkeypatch.chdir(archive.parent)
        spool = seis.spool("archive")
        monkeypatch.chdir(archive)
        with pytest.raises(ValueError, match="opened from"):
            spool.write("new", "MSEED")

    def test_links(self, archive):
        """One into the archive, and one in it to a folder elsewhere, which
        the index follows."""
        spool = seis.spool(archive)
        inside, elsewhere = archive / "inside", archive.parent / "elsewhere"
        inside.mkdir()
        elsewhere.mkdir()
        into, out = archive.parent / "into", archive / "out"
        try:
            into.symlink_to(inside, target_is_directory=True)
            out.symlink_to(elsewhere, target_is_directory=True)
        except OSError:
            pytest.skip("no links can be made here")
        for folder in (into / "new", out / "new"):
            with pytest.raises(ValueError, match="opened from"):
                spool.write(folder, "MSEED")

    def test_a_link_and_two_dots(self, archive):
        """``link/../archive`` is the archive beside the link, as the index
        takes it, and what is refused is within that one."""
        elsewhere = archive.parent / "elsewhere"
        (elsewhere / "sub").mkdir(parents=True)
        link = archive.parent / "link"
        try:
            link.symlink_to(elsewhere / "sub", target_is_directory=True)
        except OSError:
            pytest.skip("no links can be made here")
        write([trace("C")], elsewhere / "archive")
        spool = seis.spool(os.path.join(link, "..", "archive"))
        assert len(spool) == 3
        with pytest.raises(ValueError, match="opened from"):
            spool.write(archive / "new", "MSEED")
        spool.write(elsewhere / "archive" / "new", "MSEED")

    def test_refused_before_the_patches_are_read(self, archive):
        def name(patch):
            raise AssertionError("asked for a name")

        with pytest.raises(ValueError, match="opened from"):
            seis.spool(archive).write(archive / "new", "MSEED", name=name)

    def test_beside_it(self, archive):
        """A folder of a name that starts alike, and one above."""
        spool = seis.spool(archive)
        for folder in ("archive2", "a/b"):
            spool.write(archive.parent / folder, "MSEED")
            assert len(seis.spool(archive.parent / folder)) == 3
        spool.select(station="B").write(archive.parent / "b.mseed", "MSEED")

    def test_patches_given(self, archive):
        """An archive is added to with patches that are not of it."""
        spool = seis.spool(archive)
        seis.Spool([trace("C")]).write(archive / "new", "MSEED")
        assert (len(spool), len(spool.update())) == (3, 4)


def test_batches_fit_the_memory(monkeypatch):
    """As many as there is room for, and one that has none by itself."""
    sizes = [40, 40, 40, 500, 10, 95, 1]
    monkeypatch.setattr(_memory, "free_memory", lambda: 200)
    batches = [list(batch) for batch in _memory.batches(sizes)]
    assert batches == [[0, 1], [2], [3], [4], [5, 6]]
    monkeypatch.setattr(_memory, "free_memory", lambda: None)
    monkeypatch.setattr(_memory.os, "cpu_count", lambda: 1)
    assert list(_memory.batches(sizes)) == [range(4), range(4, 7)]
    # (what is free is looked up only where it decides something)
    monkeypatch.setattr(_memory, "free_memory", lambda: pytest.fail("looked up"))
    assert list(_memory.batches([500])) == [range(1)]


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
        with pytest.raises(ValueError, match=r"^patch 0: .*A is gone since"):
            files.load()

    def test_more_than_the_memory(self, tmp_path, monkeypatch):
        write([trace("A")], tmp_path, "{station}")
        files = seis.spool(tmp_path / "A")
        monkeypatch.setattr(_memory, "free_memory", lambda: 100)
        for obj in (files, files[0]):
            with pytest.raises(MemoryError, match=r"take 0\.0 GB and 0\.0 GB"):
                obj.load()
        assert seis.Spool([trace()]).load()[0] == trace()  # (held already)
        # (a step over 200 samples, of which two are kept)
        few = files.demean().select(time=(0, 2), samples=True)
        with pytest.raises(MemoryError):
            few.load()
        monkeypatch.setattr(_memory, "free_memory", lambda: 5000)
        assert few.load()[0].shape == (1, 2)

        monkeypatch.setattr(_memory, "free_memory", lambda: None)
        assert files.load()[0]._raw.is_loaded


class TestFreeMemory:
    def test_here(self):
        assert 10**6 < _memory.free_memory() < 10**15

    @staticmethod
    def made(root, monkeypatch, groups: str, files: dict):
        """A system of these files, 8 GB of its memory available."""
        files = files | {
            "proc/meminfo": "MemTotal: 16000000 kB\nMemAvailable: 8000000 kB\n",
            "proc/self/cgroup": groups,
        }
        for name, text in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{text}\n")
        monkeypatch.setattr(_memory, "_ROOT", root)
        monkeypatch.setattr(_memory.sys, "platform", "linux")
        return _memory.free_memory()

    @pytest.mark.parametrize(
        ("limits", "free"),
        [
            ({}, 8_192_000_000),
            ({"user/job": ("max", 5)}, 8_192_000_000),
            ({"user/job": (1000, 900)}, 400),  # (300 of the 900 are of files)
            ({"user/job": (1000, 900), "user": (800, 900)}, 200),
            ({"user/job": (1000, 2000)}, 0),
            ({".": (500, 400)}, 400),  # (a container sees its group as the root)
        ],
    )
    def test_groups(self, tmp_path, monkeypatch, limits, free):
        """The least that a group from the process's own up has left."""
        files = {}
        for group, (limit, used) in limits.items():
            folder = f"sys/fs/cgroup/{group}"
            files[f"{folder}/memory.max"] = limit
            files[f"{folder}/memory.current"] = used
            files[f"{folder}/memory.stat"] = (
                "anon 600\nfile 350\nshmem 50\nactive_file 100\ninactive_file 200"
            )
        assert self.made(tmp_path, monkeypatch, "0::/user/job", files) == free

    def test_a_group_out_of_sight(self, tmp_path, monkeypatch):
        """Beside what a container shows, whose root is its own group."""
        files = {
            "sys/fs/cgroup/memory.max": 500,
            "sys/fs/cgroup/memory.current": 100,
            "sys/fs/cgroup/memory.stat": "anon 100",
        }
        assert self.made(tmp_path, monkeypatch, "0::/../job", files) == 400

    def test_groups_of_version_1(self, tmp_path, monkeypatch):
        folder = "sys/fs/cgroup/memory/slurm/job_5"
        files = {
            f"{folder}/memory.limit_in_bytes": 1000,
            f"{folder}/memory.usage_in_bytes": 900,
            f"{folder}/memory.stat": (
                "active_file 1\ntotal_active_file 100\ntotal_inactive_file 200"
            ),
        }
        groups = "9:cpu,cpuacct:/slurm\n5:memory:/slurm/job_5\n0::/"
        assert self.made(tmp_path, monkeypatch, groups, files) == 400

    @pytest.mark.parametrize(("answer", "free"), [(1, 12_345), (0, None)])
    def test_windows(self, monkeypatch, answer, free):
        """What its kernel states, and nothing where it refuses."""

        def stated(status):
            status._obj.free_physical = 12_345
            return answer

        kernel = SimpleNamespace(GlobalMemoryStatusEx=stated)
        windows = SimpleNamespace(kernel32=kernel)
        monkeypatch.setattr(_memory.sys, "platform", "win32")
        monkeypatch.setattr(ctypes, "windll", windows, raising=False)
        assert _memory.free_memory() == free

    def test_elsewhere(self, tmp_path, monkeypatch):
        """The memory of the machine, or nothing known."""
        monkeypatch.setattr(_memory, "_ROOT", tmp_path)
        monkeypatch.setattr(_memory.sys, "platform", "darwin")
        sizes = {"SC_PHYS_PAGES": 1000, "SC_PAGE_SIZE": 4096}
        monkeypatch.setattr(_memory.os, "sysconf", sizes.__getitem__, raising=False)
        assert _memory.free_memory() == 4_096_000

        def unknown(name):
            raise ValueError(name)

        monkeypatch.setattr(_memory.os, "sysconf", unknown, raising=False)
        assert _memory.free_memory() is None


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
