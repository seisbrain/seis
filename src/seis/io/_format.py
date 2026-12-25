"""The format record of the `seis.io` registry, and its kinds."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

#: The kinds of data, each read as one type by ``seis.io.read_<kind>``.
KINDS = ("stations", "events", "differential_times", "velocity_model", "grid")


@dataclass(frozen=True, eq=False)
class Format:
    """
    One file format: its canonical ``name`` (lower case) and ``aliases``,
    the kinds it reads and writes, the extensions that name it, and its
    functions. ``read(source, kind, **options)`` returns the kind's shared
    type from an ``seis.io._source.Source``, or of stations and events what the
    file has (an inventory, a catalog, a table with all its columns), with those
    ``read_options`` that are given; ``write(data, dest, kind)`` writes it.
    ``sniff(source, kind)`` says whether the content is this format (never
    raising).
    """

    name: str
    description: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    read: Callable[..., Any]
    write: Callable[..., None] | None = None
    sniff: Callable[..., bool] | None = None
    extensions: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    read_options: tuple[str, ...] = ()
