"""The source layer of seis.io: sources, compression, decoding, and LF-only
atomic writes on every platform."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from io_helpers import stations, time_grid
from seis._seis import common as _common

import seis.io as sio
from seis.io import _source

HAS_ZSTD = _source._zstd() is not None
needs_zstd = pytest.mark.skipif(not HAS_ZSTD, reason="this Python has no zstd")

CSV = "network,station,latitude,longitude,elevation\nXX,ÄB,1.0,2.0,3.0\n"
COMPRESSIONS = ["gzip", "bz2", "xz", *(["zstd"] if HAS_ZSTD else [])]


def _sources(tmp_path: Path, data: bytes):
    """The same content as every kind of source."""
    path = tmp_path / "data"
    path.write_bytes(data)
    yield str(path)
    yield path
    yield data
    yield bytearray(data)
    yield memoryview(data)
    yield io.BytesIO(data)
    with open(path, "rb") as f:
        yield f


def test_every_kind_of_source_reads_the_same(tmp_path):
    want = sio.read_stations(text=CSV, file_format="csv")
    assert want["station"][0] == "ÄB"
    for source in _sources(tmp_path, CSV.encode()):
        pd.testing.assert_frame_equal(sio.read_stations(source, "csv"), want)
    pd.testing.assert_frame_equal(sio.read_stations(io.StringIO(CSV), "csv"), want)


@pytest.mark.parametrize("compression", COMPRESSIONS)
def test_compressed_content_is_recognized_whatever_its_name(tmp_path, compression):
    data = _source.compress(CSV.encode(), compression)
    assert _source.compression_of(data) == compression
    want = sio.read_stations(text=CSV, file_format="csv")
    for source in _sources(tmp_path, data):
        pd.testing.assert_frame_equal(sio.read_stations(source, "csv"), want)


@pytest.mark.parametrize("compression", COMPRESSIONS)
def test_invalid_compressed_streams_raise_value_error(compression):
    data = _source.compress(CSV.encode(), compression)
    with pytest.raises(ValueError, match=f"not a valid {compression} stream"):
        sio.read_stations(data[:-4])


@pytest.mark.parametrize(
    ("raw", "text"),
    [
        (b"a\r\nb\r\n", "a\nb\n"),
        (b"a\rb\r", "a\nb\n"),
        (b"a\nb\r\nc\rd", "a\nb\nc\nd"),
        (b"\xef\xbb\xbfa\n", "a\n"),
        (b"caf\xe9\n", "caf�\n"),  # Latin-1, not the locale's encoding
        (b"", ""),
    ],
)
def test_decoding_is_one_rule(raw, text, tmp_path):
    assert _common.decode_text(raw) == text
    (tmp_path / "f").write_bytes(raw)
    assert _common.read_text(tmp_path / "f") == text
    assert _source.open_source(raw).text() == text
    assert _source.open_source(tmp_path / "f").text() == text


def test_line_endings_and_bom_read_the_same():
    want = sio.read_stations(text=CSV, file_format="csv")
    for raw in (
        CSV.replace("\n", "\r\n").encode(),
        CSV.replace("\n", "\r").encode(),
        b"\xef\xbb\xbf" + CSV.encode(),
    ):
        pd.testing.assert_frame_equal(sio.read_stations(raw, "csv"), want)


def test_decoding_ignores_the_locale(tmp_path):
    """Windows fix: ``Path.read_text`` decodes with the locale's encoding
    (cp1252 on Windows without UTF-8 mode, ASCII under the C locale);
    seis.io decodes UTF-8 whatever the locale."""
    path = tmp_path / "s.csv"
    path.write_bytes(CSV.encode())
    code = (
        "import locale, sys, seis.io as sio; "
        f"t = sio.read_stations({str(path)!r}); "
        "print(locale.getpreferredencoding(False)); "
        "sys.exit(0 if t['station'][0] == '\\u00c4B' else 1)"
    )
    env = {
        **os.environ,
        "PYTHONUTF8": "0",
        "LC_ALL": "C",
        "LANG": "C",
        "PYTHONCOERCECLOCALE": "0",
    }
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert "utf" not in done.stdout.lower() or sys.platform == "darwin"


def test_writers_write_lf_only(tmp_path, synthetic):
    """Windows fix: ``Path.write_text`` writes CRLF on Windows; seis.io
    writes bytes with LF endings on every platform."""
    sio.write_stations(stations(), tmp_path / "s.csv")
    sio.write_stations(stations(), tmp_path / "s.xml")
    sio.write_events(synthetic.catalog, tmp_path / "c.xml")
    for name in ("s.csv", "s.xml", "c.xml"):
        data = (tmp_path / name).read_bytes()
        assert b"\n" in data and b"\r" not in data, name
    buf = io.BytesIO()
    sio.write_stations(stations(), buf, file_format="csv")
    assert b"\r" not in buf.getvalue()


def test_writes_are_atomic(tmp_path):
    path = tmp_path / "s.csv"
    sio.write_stations(stations(), path)
    old = path.read_bytes()
    # a failure before writing, and a failed write, leave the old file
    with pytest.raises(ValueError):
        sio.write_stations(stations().drop(columns="latitude"), path)
    (tmp_path / "dir.csv").mkdir()
    with pytest.raises(OSError):
        sio.write_stations(stations(), tmp_path / "dir.csv")
    assert path.read_bytes() == old
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dir.csv", "s.csv"]
    # a new write replaces the file whole
    sio.write_stations(stations().iloc[:1], path)
    assert path.read_bytes() != old
    assert len(sio.read_stations(path)) == 1


def test_library_writers_replace_atomically(tmp_path):
    path = tmp_path / "x"
    path.write_bytes(b"old")
    # a failing writer leaves the old file and no temporary
    with pytest.raises(RuntimeError), _source.replacing(path) as tmp:
        tmp.write_bytes(b"partial")
        raise RuntimeError("disk full")
    assert path.read_bytes() == b"old"
    with _source.replacing(path) as tmp:
        assert tmp.name == "x" and tmp.parent.parent == tmp_path
        tmp.write_bytes(b"new")
    assert path.read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["x"]
    # a file is never written over a directory (nor its contents removed)
    store = tmp_path / "store"
    store.mkdir()
    (store / "keep").write_bytes(b"1")
    with pytest.raises(IsADirectoryError), _source.replacing(store):
        pass
    with pytest.raises(IsADirectoryError):
        sio.write_grid(time_grid(), store, file_format="netcdf")
    assert [p.name for p in store.iterdir()] == ["keep"]


def test_directories_are_created_whole_and_never_replaced(tmp_path):
    path = tmp_path / "store"
    with pytest.raises(RuntimeError), _source.creating_directory(path) as tmp:
        tmp.mkdir()
        raise RuntimeError("disk full")
    assert not list(tmp_path.iterdir())
    with _source.creating_directory(path) as tmp:
        tmp.mkdir()
        (tmp / "a").write_bytes(b"1")
    assert [p.name for p in path.iterdir()] == ["a"]
    assert [p.name for p in tmp_path.iterdir()] == ["store"]
    with pytest.raises(FileExistsError), _source.creating_directory(path):
        pass
    # made meanwhile by someone else: kept, and the new one removed
    other = tmp_path / "other"
    with pytest.raises(FileExistsError), _source.creating_directory(other) as tmp:
        tmp.mkdir()
        other.mkdir()
        (other / "theirs").write_bytes(b"2")
    assert [p.name for p in other.iterdir()] == ["theirs"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other", "store"]


def test_file_objects_get_every_byte():
    whole = io.BytesIO()
    sio.write_stations(stations(), whole, "csv")

    class Trickle(io.RawIOBase):
        def __init__(self):
            self.out = bytearray()

        def writable(self):
            return True

        def write(self, b):
            self.out += bytes(b[:1])
            return 1

    f = Trickle()
    sio.write_stations(stations(), f, "csv")
    assert bytes(f.out) == whole.getvalue()

    class Stuck(Trickle):
        def write(self, b):
            return 0

    with pytest.raises(OSError, match="took no bytes"):
        sio.write_stations(stations(), Stuck(), "csv")

    class Uncounted:
        def __init__(self):
            self.out = b""

        def write(self, b):
            self.out += bytes(b)

    u = Uncounted()
    sio.write_stations(stations(), u, "csv")
    assert u.out == whole.getvalue()


def test_source_errors(tmp_path):
    # both or neither is a bad value: ValueError, as for every reader
    with pytest.raises(ValueError, match="not both"):
        _source.open_source(b"x", text="x")
    with pytest.raises(TypeError, match="must be a str"):
        _source.open_source(text=b"x")
    with pytest.raises(ValueError, match="give a file"):
        _source.open_source()
    with pytest.raises(TypeError, match="not int"):
        _source.open_source(3)

    class Odd:
        def read(self):
            return 3

    with pytest.raises(TypeError, match="returned int"):
        _source.open_source(Odd())
    with pytest.raises(FileNotFoundError):
        _source.open_source(tmp_path / "missing")
    src = _source.open_source(tmp_path)
    assert src.is_dir and src.prefix() == b"" and repr(src).startswith("Source(")
    with pytest.raises(ValueError, match="is a directory"):
        src.data()
    with pytest.raises(ValueError, match="needs a path"):
        _source.open_source(b"x").require_path("this")
    with pytest.raises(TypeError, match="destination"):
        _source.write_bytes(3, b"x")
    with pytest.raises(TypeError, match="written to a path"):
        _source.require_path(io.BytesIO(), "this")


def test_sources_of_files(tmp_path):
    path = tmp_path / "cat.xml.gz"
    path.write_bytes(_source.compress(b"<x/>", "gzip"))
    src = _source.open_source(path)
    assert (src.extension, src.data(), src.prefix()) == (".xml", b"<x/>", b"<x/>")
    plain = tmp_path / "a.CSV"
    plain.write_bytes(b"a,b\n")
    src = _source.open_source(plain)
    assert (src.extension, src.prefix(), src.data()) == (".csv", b"a,b\n", b"a,b\n")
    assert src.text() == "a,b\n"
    with open(plain, "rb") as f:
        assert _source.open_source(f).extension == ".csv"
    named = io.BytesIO(b"x")
    named.name = 3  # (not a file name)
    assert _source.open_source(named).name == "<BytesIO>"
    assert _source.suffix(None) == "" and _source.suffix("noext") == ""
    lazy = _source.Source("p", path=plain)
    assert lazy.prefix() == b"a,b\n"
    assert _source.Source("q", path=tmp_path / "root").prefix() == b""


@pytest.mark.parametrize(
    "suffix", [".gz", ".bz2", ".xz", *([".zst"] if HAS_ZSTD else [])]
)
def test_writers_compress_by_suffix(tmp_path, suffix):
    path = tmp_path / f"s.csv{suffix}"
    sio.write_stations(stations(), path)
    assert _source.compression_of(path.read_bytes()) is not None
    pd.testing.assert_frame_equal(
        sio.read_stations(path), sio.read_stations(tmp_path / path.name)
    )


@needs_zstd
def test_without_zstd(tmp_path, monkeypatch):
    data = _source.compress(CSV.encode(), "zstd")
    monkeypatch.setattr(_source, "_zstd", lambda: None)
    with pytest.raises(ValueError, match="no zstd support"):
        sio.read_stations(data)
    with pytest.raises(ValueError, match="no zstd support"):
        sio.write_stations(stations(), tmp_path / "s.csv.zst")
    with pytest.raises(ValueError, match="not a valid gzip"):
        sio.read_stations(b"\x1f\x8bbroken")


@needs_zstd
def test_zstd_module(monkeypatch):
    import builtins

    real = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "compression":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    assert _source._zstd() is None
    monkeypatch.undo()
    assert _source._zstd() is not None
