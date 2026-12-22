"""The patches of a spool, each written to a file of its own in a folder."""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Iterator
from datetime import datetime
from pathlib import PurePath
from string import Formatter

import numpy as np

from seis._patch._memory import free_memory
from seis._seis import patch as _bindings

#: The name of a file that is given none, before the extension of its format.
NAME = "{network}.{station}.{location}.{channel}__{time_min:%Y-%m-%dT%H-%M-%S}"

#: How a time is written where a name does not say it, which no system
#: refuses in a name.
_TIME = "%Y-%m-%dT%H-%M-%S"

#: What codes and attrs do not bring into a name: separators of folders and
#: what some system refuses.
_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')

#: The samples that are computed at once fill this part of the free memory.
_ROOM = 0.5


class _Fields(Formatter):
    """A name's format over the fields of a patch, all that it can name."""

    def get_field(self, field_name, args, kwargs):
        if field_name not in kwargs:
            raise ValueError(
                f"name: {field_name!r} is none of the fields {', '.join(kwargs)}"
            )
        return kwargs[field_name], field_name

    def format_field(self, value, format_spec):
        if isinstance(value, np.datetime64):
            value = value.astype("datetime64[us]").item()
        if value in (None, ""):  # (what this patch lacks takes no format)
            return ""
        if isinstance(value, str):
            value = _UNSAFE.sub("_", value)
        elif isinstance(value, datetime):
            format_spec = format_spec or _TIME
        return super().format_field(value, format_spec)


def _fields(patch, index: int) -> dict:
    """What a name can say of a patch: the codes its channels share, its
    attrs, its first and last time and where it stands in the spool."""
    fields = dict(patch.attrs)
    try:
        coded = _bindings.read_codes(patch._raw)
    except ValueError:  # (a spectrum, say, which no file holds: left out later)
        coded = {"network": [], "station": [], "location": [], "channel": []}
    for name, codes in coded.items():
        fields[name] = codes[0] if len(set(codes)) == 1 else ""
    time = patch.coords.get("time")
    dated = time is not None and time.dtype.kind == "M" and time.size
    for name in ("time_min", "time_max"):
        fields[name] = None
        if dated:
            at = time.min() if name == "time_min" else time.max()
            fields[name] = at
    return fields | {"index": index}


def _names(fields: list[dict], name: str | None, extension: str) -> Iterator[str]:
    """The name of each file, of what `_fields()` gives of its patch, with
    ``name`` as given to `write()`."""
    blank = dict.fromkeys(field for held in fields for field in held)
    for held in fields:
        filled = _Fields().vformat(NAME if name is None else name, (), blank | held)
        if name is None:  # (a patch without codes or times)
            filled = (filled.strip("._") or "patch") + extension
        yield _checked(filled)


def _checked(name) -> str:
    """A name as given, refused where it is none in the folder."""
    if not isinstance(name, str | os.PathLike):
        raise TypeError(f"name: the function gave {name!r}, which is no name")
    name = os.fspath(name)
    path = PurePath(name)
    if not path.name or name.endswith(("/", "\\")):
        raise ValueError(f"name: {name!r} names no file")
    if path.anchor or ".." in path.parts:
        raise ValueError(f"name: {name!r} leaves the folder")
    return os.path.normpath(name)  # (one spelling of one file)


def _apart(names: Iterator[str], extension: str) -> Iterator[str]:
    """The names, with a number where one was there before: before the
    extension of the format, else at the end. Letters of either case are
    one, as some file systems take them."""
    taken, times = set(), Counter()
    for name in names:
        stem, end = name, ""
        if name.lower().endswith(extension):
            stem, end = name[: -len(extension)], name[-len(extension) :]
        out = name
        while out.casefold() in taken:
            times[name.casefold()] += 1
            out = f"{stem}_{times[name.casefold()]}{end}"
        taken.add(out.casefold())
        yield out


def _batches(sizes: list[int]) -> Iterator[range]:
    """Runs of patches that are computed at once: as many as the free
    memory has room for, and few enough to stop between them."""
    first = 0
    while first < len(sizes):
        free = free_memory()
        room = float("inf") if free is None else free * _ROOM
        stop, held = first, 0
        while stop < len(sizes) and stop - first < 4 * (os.cpu_count() or 1):
            held += sizes[stop]
            if held > room and stop > first:
                break
            stop += 1
        yield range(first, stop)
        first = stop


def write_folder(spool, folder, writer: _bindings.Writer, name) -> None:
    """Each patch to a file of its own (`seis.Spool.write()`)."""
    from seis.core import _warn  # (it imports pandas)
    from seis.core._progress import Progress
    from seis.warnings import PatchSkippedWarning

    extension = writer.extension
    if not (name is None or isinstance(name, str) or callable(name)):
        raise TypeError(f"name: {name!r} is neither a format nor a function")
    # Of each patch its files, what names them, and the bytes of samples that
    # the largest step takes and gives, with its work or the file's bytes. The
    # patches are let go, with what a function read of them.
    told, files, sizes, failed = [], [], {}, []
    for k in range(len(spool)):
        try:
            patch = spool[k]
        except (OSError, ValueError) as error:  # (a file that its row needs)
            failed.append((k, error))
            continue
        parts = _channels(patch) if writer.one_channel else [patch]
        told += [name(p) if callable(name) else _fields(p, k) for p in parts]
        files.append((k, len(parts)))
        sizes[k] = patch._raw.working_bytes + patch.size * max(patch.dtype.itemsize, 8)
    given = callable(name)
    names = map(_checked, told) if given else _names(told, name, extension)
    paths = [str(PurePath(folder, name)) for name in _apart(names, extension)]
    folders = {str(parent) for path in paths for parent in PurePath(path).parents}
    if both := [path for path in paths if path in folders]:
        raise ValueError(f"name: {both[0]} would be a file and a folder")
    if there := [path for path in paths if os.path.lexists(path)]:
        raise FileExistsError(
            f"{len(there)} of the {len(paths)} files are there, the first "
            f"{there[0]}; nothing is written over them: give another folder or name"
        )
    for path in {os.path.dirname(path) for path in paths} | {folder}:
        os.makedirs(path, exist_ok=True)
    paths = iter(paths)
    jobs = [(k, [next(paths) for _ in range(n)]) for k, n in files]
    with Progress(len(jobs), "patches done") as progress:
        for batch in _batches(list(sizes.values())):
            now = jobs[batch.start : batch.stop]
            errors = spool._raw.write_each(now, writer)
            failed += [(k, e) for (k, _), e in zip(now, errors, strict=True) if e]
            progress.update(batch.stop)
    failed.sort(key=lambda of: of[0])
    if failed and len(failed) == len(spool):
        (k, error), *_ = failed
        raise _bindings.of_patch(k, error) from None
    _warn.warn_events(
        PatchSkippedWarning,
        "not written, as they could not be read or processed, or the format does "
        "not hold them",
        [str(_bindings.of_patch(k, error)) for k, error in failed],
        noun="patch(es)",
    )


def load(spool) -> _bindings.Spool:
    """The samples of each patch in memory (`seis.Spool.load()`)."""
    patches = list(spool)
    fitting(patches, "the patches")
    held = []
    for batch in _batches([patch._raw.working_bytes for patch in patches]):
        held += spool._raw.load(list(batch))
    return spool._raw.holding(held)


def fitting(patches: list, what: str) -> None:
    """Refuse to hold the samples of these patches where the free memory is
    less than they take, with the largest step that makes one."""
    size = work = 0
    for patch in patches:
        if not patch._raw.is_loaded:
            own = patch.size * patch.dtype.itemsize
            size, work = size + own, max(work, patch._raw.working_bytes - own)
    size += work
    free = free_memory()
    if free is not None and size > free:
        raise MemoryError(
            f"load: the samples take {size / 1e9:.1f} GB and {free / 1e9:.1f} GB of "
            f"memory are free; use {what} one at a time, or write them to files"
        )


def _channels(patch) -> list:
    """A patch of each channel, for a format that holds one."""
    if patch.ndim != 2 or "time" not in patch.dims:
        return [patch]
    (dim,) = set(patch.dims) - {"time"}
    rows = range(patch.shape[patch.get_axis(dim)])
    parts = [patch.select(samples=True, **{dim: (k, k + 1)}) for k in rows]
    return parts or [patch]
