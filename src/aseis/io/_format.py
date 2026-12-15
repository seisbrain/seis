"""The format record of the :mod:`aseis.io` registry, its kinds and errors."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

#: The kinds of data, each read as one type by ``aseis.io.read_<kind>``.
KINDS = ("stations", "events", "picks", "differential_times", "velocity_model", "grid")


class FormatError(ValueError):
    """A format that cannot be detected, is unknown, or does not hold the
    kind of data asked for. The message names the formats to choose from
    and the ``format=`` to pass."""


@dataclass(frozen=True, eq=False)
class Format:
    """
    One file format: its canonical ``name`` (lower case) and ``aliases``,
    the kinds it reads and writes, the extensions that name it, and its
    functions. ``read(source, kind, **options)`` returns the kind's shared
    type from an ``aseis.io._source.Source``; ``write(data, dest, kind,
    **options)`` writes it. ``sniff(source, kind)`` says whether the
    content is this format (never raising). ``read_options`` and
    ``write_options`` are the keywords each accepts (None: passed on
    unchecked, for ObsPy's formats). ``module`` holds the format's
    lossless functions.
    """

    name: str
    module: str
    description: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    read: Callable[..., Any]
    write: Callable[..., None] | None = None
    sniff: Callable[..., bool] | None = None
    extensions: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    read_options: tuple[str, ...] | None = ()
    write_options: tuple[str, ...] | None = ()
