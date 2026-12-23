"""
The source layer of `seis.io`: what every reader reads from and every
writer writes to.

Reading. A source is a path (``str`` or `os.PathLike`; a ``str`` is
always a path, never content), ``bytes``, ``bytearray`` or ``memoryview``, or
a binary or text file object (read from its position to its end; a text
file object's own decoding applies), or literal text through ``text=``.
Compressed content (gzip, bz2, xz and zstd) is recognized by its leading
bytes, whatever the file is called, and decompressed in memory. Text is
decoded in Rust (``seis._seis.common.decode_text``): UTF-8 with invalid
sequences replaced by U+FFFD, a leading byte order mark dropped, and every
line ending (``\\n``, ``\\r\\n``, a lone ``\\r``) made ``\\n``. The locale's
encoding is never used, so a file reads the same on Windows as elsewhere.

Writing. Writers take a path or a binary file object. Text is encoded as
UTF-8 with ``\\n`` line endings and written as bytes (never through a
text-mode file, which on Windows would write ``\\r\\n``). A path is written
atomically: a temporary file next to it is written and renamed over it
(``seis._seis.common.write_file``), so the path holds the old contents or
the new ones, never a part, and a failed write leaves the old file and no
temporary file. A path ending in ``.gz``, ``.bz2``, ``.xz`` or ``.zst`` is
compressed accordingly.
"""

from __future__ import annotations

import bz2
import contextlib
import errno
import gzip
import lzma
import os
import shutil
import tempfile
import zlib
from collections.abc import Generator
from pathlib import Path, PurePath

import pandas as pd
import pyarrow as pa

from seis._seis import common as _common

#: Bytes read from the start of a source for format detection.
PREFIX = 64 << 10

#: Compressions by leading bytes.
_MAGIC = (
    ("gzip", b"\x1f\x8b"),
    ("bz2", b"BZh"),
    ("xz", b"\xfd7zXZ\x00"),
    ("zstd", b"\x28\xb5\x2f\xfd"),
)

#: Compressions by file name suffix (lower case).
COMPRESSIONS = {".gz": "gzip", ".bz2": "bz2", ".xz": "xz", ".zst": "zstd"}


def _zstd():
    """Python's zstd module (3.14's ``compression.zstd``), or None when this
    Python was built without it."""
    try:
        from compression import zstd
    except ImportError:
        return None
    return zstd


def _errors() -> tuple[type[Exception], ...]:
    zstd = _zstd()
    extra = (zstd.ZstdError,) if zstd is not None else ()
    return (OSError, EOFError, ValueError, zlib.error, lzma.LZMAError, *extra)


def compression_of(head: bytes) -> str | None:
    """The compression of content starting with ``head``, or None."""
    return next((name for name, magic in _MAGIC if head.startswith(magic)), None)


def decompress(data: bytes, compression: str, name: str) -> bytes:
    """``data`` decompressed; ``ValueError`` naming ``name`` if it is not a
    valid stream."""
    if compression == "zstd":
        zstd = _zstd()
        if zstd is None:
            raise ValueError(
                f"{name} is zstd-compressed, and this Python has no zstd support "
                "(compression.zstd); decompress it first"
            )
        unpack = zstd.decompress
    else:
        unpack = {"gzip": gzip.decompress, "bz2": bz2.decompress}.get(
            compression, lzma.decompress
        )
    try:
        return unpack(data)
    except _errors() as e:
        raise ValueError(f"{name} is not a valid {compression} stream: {e}") from e


def compress(data: bytes, compression: str) -> bytes:
    """``data`` compressed (gzip without a time stamp, so output is
    reproducible)."""
    if compression == "gzip":
        return gzip.compress(data, mtime=0)
    if compression == "bz2":
        return bz2.compress(data)
    if compression == "xz":
        return lzma.compress(data)
    zstd = _zstd()
    if zstd is None:
        raise ValueError(
            "this Python has no zstd support (compression.zstd); write without "
            "the .zst suffix"
        )
    return zstd.compress(data)


def suffix(name: str | None) -> str:
    """The lower-case extension of a file name, after a compression suffix
    (``"cat.xml.gz"`` gives ``".xml"``); ``""`` without one."""
    if not name:
        return ""
    path = PurePath(name)
    if path.suffix.lower() in COMPRESSIONS:
        path = path.with_suffix("")
    return path.suffix.lower()


class Source:
    """
    One input of a reader: a file or directory on disk (``path``), or
    content in memory (``data``, decompressed). ``name`` names it in error
    messages, ``extension`` is its file extension for format detection.
    """

    def __init__(
        self,
        name: str,
        *,
        path: Path | None = None,
        data: bytes | None = None,
        extension: str = "",
    ):
        self.name = name
        self.path = path
        self.extension = extension
        self._data = data
        self._prefix: bytes | None = None

    @property
    def is_dir(self) -> bool:
        """Whether the source is a directory."""
        return self.path is not None and self.path.is_dir()

    def data(self) -> bytes:
        """The (decompressed) contents; ``ValueError`` for a directory."""
        if self._data is None:
            if self.is_dir:
                raise ValueError(f"{self.name} is a directory, not a file")
            self._data = self.require_path("its contents").read_bytes()
        return self._data

    def prefix(self) -> bytes:
        """At most `PREFIX` bytes from the start (empty for a
        directory or a grid root, which are not files)."""
        if self._prefix is None:
            if self._data is not None:
                self._prefix = self._data[:PREFIX]
            elif self.path is not None and self.path.is_file():
                with open(self.path, "rb") as f:
                    self._prefix = f.read(PREFIX)
            else:
                self._prefix = b""
        return self._prefix

    def text(self) -> str:
        """The contents decoded as text (see the module docstring)."""
        if self._data is None and self.path is not None and not self.is_dir:
            return _common.read_text(self.path)
        return _common.decode_text(self.data())

    def require_path(self, what: str) -> Path:
        """The path of the source; ``ValueError`` if it is content in memory
        (``what`` says what needs the path)."""
        if self.path is None:
            raise ValueError(f"{what} needs a path on disk, not {self.name}")
        return self.path

    def __repr__(self) -> str:
        return f"Source({self.name!r})"


def open_source(source=None, *, text: str | None = None) -> Source:
    """
    The `Source` of a reader's ``source`` (or ``path``) or ``text=``: every
    reader of `seis.io` and of the programs' ``io`` modules reads through
    it. ``ValueError`` for both or neither, or for compressed content that
    is not a valid stream; ``TypeError`` for any other kind of source,
    ``OSError`` for a path that cannot be read.
    """
    if text is not None:
        if source is not None:
            raise ValueError("give a file or text=, not both")
        if not isinstance(text, str):
            raise TypeError(f"text: must be a str, got {type(text).__name__}")
        return Source("<text>", data=text.encode("utf-8", "surrogatepass"))
    if source is None:
        raise ValueError("give a file (a path, bytes or a file object) or text=")
    if isinstance(source, str | os.PathLike):
        path = Path(source)
        name = str(path)
        if path.is_dir():
            return Source(name, path=path, extension=suffix(path.name))
        with open(path, "rb") as f:
            head = f.read(PREFIX)
        compression = compression_of(head)
        if compression is None:
            out = Source(name, path=path, extension=suffix(path.name))
            out._prefix = head
            return out
        data = decompress(path.read_bytes(), compression, name)
        return Source(name, data=data, extension=suffix(path.name))
    if isinstance(source, bytes | bytearray | memoryview):
        data, name, file_name = bytes(source), f"<{type(source).__name__}>", None
    elif callable(getattr(source, "read", None)):
        data = source.read()
        if isinstance(data, str):
            data = data.encode("utf-8", "surrogatepass")
        elif not isinstance(data, bytes | bytearray | memoryview):
            raise TypeError(
                f"the file object's read() returned {type(data).__name__}, not "
                "bytes or str"
            )
        file_name = getattr(source, "name", None)
        file_name = file_name if isinstance(file_name, str) else None
        data, name = bytes(data), file_name or f"<{type(source).__name__}>"
    else:
        raise TypeError(
            "a source is a path (str or os.PathLike), bytes, or a file object, "
            f"not {type(source).__name__}; pass literal text as text="
        )
    compression = compression_of(data)
    if compression is not None:
        data = decompress(data, compression, name)
    return Source(name, data=data, extension=suffix(file_name))


def source_text(source=None, *, text: str | None = None) -> str:
    """The text of a reader's ``source`` (or ``path``) or ``text=``, exactly
    one of them, decoded as `open_source()` says."""
    return open_source(source, text=text).text()


def text_arrays(columns: dict) -> dict:
    """The ``columns`` of a reader's binding with the text ones (pyarrow
    ``large_string`` arrays) as pandas ``str`` arrays, without a copy."""
    return {
        k: pd.array(v, dtype="str") if isinstance(v, pa.Array) else v
        for k, v in columns.items()
    }


# ------------------------------------------------------------------ writing


def is_path(dest) -> bool:
    """Whether a writer's destination is a path."""
    return isinstance(dest, str | os.PathLike)


def write_bytes(dest, data: bytes) -> None:
    """
    Write ``data`` to ``dest``: a path (atomically, compressed by its
    suffix) or a binary file object (at its position).
    """
    if is_path(dest):
        path = Path(dest)
        compression = COMPRESSIONS.get(path.suffix.lower())
        if compression is not None:
            data = compress(data, compression)
        _common.write_file(path, data)
    elif callable(getattr(dest, "write", None)):
        _write_all(dest, data)
    else:
        raise TypeError(
            "a destination is a path (str or os.PathLike) or a binary file "
            f"object, not {type(dest).__name__}"
        )


def _write_all(f, data: bytes) -> None:
    """Write all of ``data`` to the file object ``f``, which (unbuffered) may
    take part of it per call."""
    view = memoryview(data)
    while view:
        n = f.write(view)
        if n is None:  # (a writer that does not count takes everything)
            return
        if n <= 0:
            raise OSError(f"the file object took no bytes ({n!r} from write())")
        view = view[n:]


def write_text(dest, text: str) -> None:
    """Write ``text`` to ``dest`` as UTF-8, its ``\\n`` line endings as
    they are (`write_bytes()`)."""
    write_bytes(dest, text.encode("utf-8"))


def require_path(dest, what: str) -> Path:
    """``dest`` as a path; ``TypeError`` if it is not one (``what`` names
    the format that needs it)."""
    if not is_path(dest):
        raise TypeError(f"{what} is written to a path, not {type(dest).__name__}")
    return Path(dest)


def _temporary_dir(path: Path) -> Path:
    """A new, empty directory next to ``path``, made for this call alone."""
    return Path(
        tempfile.mkdtemp(prefix=f"{path.name}.", suffix=".tmp", dir=path.parent)
    )


@contextlib.contextmanager
def replacing(path: Path) -> Generator[Path]:
    """
    A path, in a new directory next to ``path``, for a writer that writes a
    file itself (a NetCDF library). When the block succeeds the file is
    renamed over ``path`` (``seis._seis.common.rename_over``); either way
    the directory is removed, so a failure leaves ``path`` unchanged.
    ``IsADirectoryError`` if ``path`` is a directory.
    """
    if path.is_dir():
        raise IsADirectoryError(
            errno.EISDIR, "cannot write a file over a directory", str(path)
        )
    folder = _temporary_dir(path)
    try:
        tmp = folder / path.name
        yield tmp
        _common.rename_over(tmp, path)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@contextlib.contextmanager
def creating_directory(path: Path) -> Generator[Path]:
    """
    A path, in a new directory next to ``path``, for a writer that writes
    a directory (a zarr store). When the block succeeds the directory is
    renamed to ``path``, so ``path`` is either absent or complete; either
    way the temporary directory is removed. A directory cannot be renamed
    over another on every platform, so ``FileExistsError`` if ``path``
    exists.
    """

    def check() -> None:
        if os.path.lexists(path):
            raise FileExistsError(
                errno.EEXIST, "exists; remove it to write a new one", str(path)
            )

    check()
    folder = _temporary_dir(path)
    try:
        tmp = folder / path.name
        yield tmp
        check()
        tmp.rename(path)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
