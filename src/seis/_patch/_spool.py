"""The spool."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

from seis._patch import _convert
from seis._patch._patch import Patch, _writer
from seis._seis import patch as _bindings

if TYPE_CHECKING:
    import pandas as pd


class Spool:
    """
    Patches in order, to select from, join and iterate over.

    It has the names and the semantics of DASCore's spool. A spool never
    changes: each method returns a new one. The samples of patches from
    files are read when a patch's `seis.Patch.data` is first used. Use
    `seis.spool()` to open files.

    Parameters
    ----------
    patches : iterable of Patch
        The patches.

    Examples
    --------
    ```python
    import seis

    spool = seis.spool(["day1.mseed", "day2.mseed"])
    for patch in spool.select(station="ANMO").chunk(time=None):
        print(patch)
    ```
    """

    __slots__ = ("_raw",)
    _raw: _bindings.Spool

    def __init__(self, patches: Iterable[Patch] = ()):
        patches = [patches] if isinstance(patches, Patch) else list(patches)
        for patch in patches:
            if not isinstance(patch, Patch):
                raise TypeError(
                    f"patches: {type(patch).__name__} is not a seis.Patch; "
                    "seis.spool() converts files, ObsPy and DASCore objects"
                )
        self._raw = _bindings.Spool.make([patch._raw for patch in patches])

    @classmethod
    def _of(cls, raw: _bindings.Spool) -> Spool:
        spool = object.__new__(cls)
        spool._raw = raw
        return spool

    def __len__(self) -> int:
        return len(self._raw)

    def __iter__(self) -> Iterator[Patch]:
        return (self[k] for k in range(len(self)))

    def __getitem__(self, index):
        """The patch at an index, or the spool of a slice."""
        if isinstance(index, slice):
            return Spool._of(self._raw.take(list(range(*index.indices(len(self))))))
        index = index.__index__()
        at = index + len(self) if index < 0 else index
        if not 0 <= at < len(self):
            raise IndexError(f"index {index} of a spool of {len(self)} patches")
        return Patch._of(self._raw.get(at))

    def get_channels(self) -> pd.DataFrame:
        """
        List the channels, without reading samples.

        A channel is told by its codes and its sampling rate (rates that
        differ in their last digits are one, the lowest). The channels of a
        patch that have the same codes, or none, as a cable's, have one row
        together. Two cables are told apart as by `chunk()`, by the labels of
        their channels, such as their distances.

        Returns
        -------
        pandas.DataFrame
            A row for each channel, in the order of the spool: ``seed_id``
            (``NET.STA.LOC.CHA``), ``network``, ``station``, ``location``,
            ``channel``, ``sampling_rate`` (Hz), ``starttime`` (of its first
            sample, ``datetime64[ns]``), ``endtime`` (of its last),
            ``n_channels`` (how many the row stands for: 1 with codes of its
            own), ``n_records`` (the patches it is in) and ``n_samples`` (in
            all, of each channel).

        Raises
        ------
        ValueError
            If a patch is no waveform: it has no ``time`` of evenly spaced
            times, or several dimensions beside it.

        See Also
        --------
        get_gaps : The gaps between the records of each channel.

        Examples
        --------
        ```python
        channels = seis.spool("day.mseed").get_channels()
        channels[channels["station"] == "ANMO"]
        ```
        """
        from seis.core import _contents

        return _contents.channels(self)

    def get_gaps(self) -> pd.DataFrame:
        """
        List the gaps and overlaps between the records of each channel,
        without reading samples.

        Two records go on from one another where the next one starts within a
        fifth of a sample of where the last one ends. `chunk()` joins them
        where their steps and dtypes are the same too. Channels are told apart
        as in `get_channels()`, and a cable has one row for each gap.

        Returns
        -------
        pandas.DataFrame
            A row for each gap or overlap, by channel and time: ``seed_id``,
            ``network``, ``station``, ``location``, ``channel``,
            ``sampling_rate`` (Hz), ``starttime`` (the last sample before,
            ``datetime64[ns]``), ``endtime`` (the first one after) and
            ``duration`` (s), the time without samples: 0.03 where 3 samples
            are missing at 100 Hz, and negative for an overlap: -0.03 where
            3 samples are there twice.

        Raises
        ------
        ValueError
            As `get_channels()`.

        Notes
        -----
        A record is compared with the latest end of those before it, so one
        that lies within another is an overlap and starts no gap.

        Examples
        --------
        ```python
        gaps = seis.spool("day.mseed").get_gaps()
        gaps[gaps["duration"] > 60.0]  # s
        ```
        """
        from seis.core import _contents

        return _contents.gaps(self)

    def select(self, *, samples: bool = False, **queries) -> Spool:
        """
        Select patches by attrs and coordinates.

        Patches outside the queries are left out, and the others are cut
        to them.

        Parameters
        ----------
        samples : bool, default False
            Whether `queries` count samples of each patch rather than
            labels.
        **queries
            What to keep of each attr or coordinate by name: for a
            coordinate as in `seis.Patch.select()`; for an attr its value,
            a pattern or a list of values. A name that some patch holds as
            an attr is looked up among the attrs of every patch.

        Returns
        -------
        Spool
            The selection.

        Examples
        --------
        ```python
        spool.select(network="IU", station=["ANMO", "COLA"])
        spool.select(time=("2024-01-01T10:00", "2024-01-01T11:00"))
        ```
        """
        return Spool._of(self._raw.select(queries, samples))

    def chunk(self, **dims) -> Spool:
        """
        Join the patches that follow one another along a dimension.

        Patches join where the next one starts within a fifth of a step of
        where the last one ends, as DASCore's do. The joined patch has one
        evenly spaced coordinate from its first label, so labels after a
        small gap or overlap can move by that much.

        Where patches have station codes (network, station, location and
        channel), each channel joins along ``time`` with its own next piece,
        whichever channels the patches hold beside it: a patch is cut where
        some of its channels have another next piece than the others. The
        pieces must have exactly the same step. The numbers of ``channel``
        only count the channels of a file, and the joined patch has those of
        its first part. Patches with one code for several channels, as a
        cable's, join as a whole where all their channels are the same.

        Patches without codes join as DASCore's do, also where their steps
        differ by up to 5 %: all samples go on one grid then, whose labels
        can be off by many steps. Select those of one step first where this
        matters.

        Parameters
        ----------
        **dims
            The dimension and None: ``time=None`` joins all patches without
            a gap between them. Chunks of a given length are not supported
            yet.

        Returns
        -------
        Spool
            One patch for each stretch without gaps. Samples of one channel
            that overlap are kept once. Patches of different dtypes or
            dimensions stay apart, as do those whose channels differ in
            another coordinate, such as ``distance``. Patches without samples
            are left out.

        Raises
        ------
        ValueError
            If patches that follow one another differ in an attr. The parts
            of one recording can differ in ``mseed_encoding`` or
            ``mseed_record_length``, where the digitizer's settings were
            changed; clear it first, as in the example.

        Examples
        --------
        ```python
        joined = spool.chunk(time=None)
        patches = [patch.update_attrs(mseed_encoding=None) for patch in spool]
        joined = seis.Spool(patches).chunk(time=None)
        ```
        """
        if len(dims) != 1:
            raise TypeError("chunk takes one dimension, as chunk(time=None)")
        ((dim, length),) = dims.items()
        if length is not None and length is not ...:
            raise NotImplementedError(
                f"chunks of a given length ({dim}={length!r}) are not supported "
                f"yet; use spool.to_dascore().chunk({dim}={length!r})"
            )
        return Spool._of(self._raw.merge(dim))

    def write(self, path, file_format: str, file_version=None, **options) -> None:
        """
        Write every patch to one miniSEED file, in order.

        Each patch is read when it is written. A file that is there is
        replaced, only once the new one is complete. SAC holds one channel a
        file: see `seis.Patch.write()`.

        Parameters
        ----------
        path : str or path
            The file.
        file_format : {"MSEED"}
            The format.
        file_version : int, optional
            2 (the default) or 3.
        **options
            Those of `seis.Patch.write()`.

        Examples
        --------
        ```python
        spool.write("days.mseed", "MSEED")
        ```
        """
        writer = _writer(file_format, file_version, options)
        self._raw.write(os.path.expanduser(path), writer)

    def to_dascore(self):
        """
        Convert to a DASCore spool, which needs DASCore installed.

        Returns
        -------
        dascore.BaseSpool
            The spool of the patches, all read into memory.
        """
        return _convert.import_dascore().spool([p.to_dascore() for p in self])

    @classmethod
    def from_dascore(cls, spool) -> Spool:
        """
        Make a spool of a DASCore spool.

        Parameters
        ----------
        spool : dascore.BaseSpool
            The spool, whose patches are all read into memory.

        Returns
        -------
        Spool
            The patches in the same order.
        """
        return cls(Patch.from_dascore(patch) for patch in spool)

    def to_obspy(self):
        """
        Convert to an ObsPy stream.

        Returns
        -------
        obspy.Stream
            The traces of every patch (`seis.Patch.to_obspy()`).
        """
        stream = _convert.import_obspy().Stream()
        for patch in self:
            stream += patch.to_obspy()
        return stream

    @classmethod
    def from_obspy(cls, stream) -> Spool:
        """
        Make a spool of an ObsPy stream.

        Parameters
        ----------
        stream : obspy.Stream
            The stream.

        Returns
        -------
        Spool
            One patch for each trace (`seis.Patch.from_obspy()`).
        """
        return cls(Patch.from_obspy(trace) for trace in stream)

    def __eq__(self, other) -> bool:
        """Whether the two hold equal patches in the same order, as DASCore
        compares spools: no file is read, patches of files are compared by
        what they are read from."""
        if not isinstance(other, Spool):
            return NotImplemented
        return len(self) == len(other) and all(
            a._equals(b, read=False) for a, b in zip(self, other, strict=True)
        )

    __hash__ = None  # holds patches

    def __reduce__(self):
        return Spool, (list(self),)

    def __repr__(self) -> str:
        n = len(self)
        return f"<seis.Spool of {n} patch{'' if n == 1 else 'es'}>"


def spool(obj) -> Spool:
    """
    Make a spool of files, patches or the objects of ObsPy and DASCore.

    Files of the formats that seis's Rust readers know are read without
    ObsPy or DASCore: miniSEED, SAC and the common DAS formats. Their
    samples are read when first used.

    In a miniSEED file, records join into one patch where the next one
    starts within half a sample of where the last one ends, as in ObsPy.
    Files are not joined with one another; ``spool.chunk(time=None)`` does
    that. A patch has the start of its first record and the step that the
    file states. Where the digitizer's clock drifts, later labels are off by
    the drift: 86 ms after a day for a clock 1 ppm off.

    Parameters
    ----------
    obj : path, Patch, obspy.Stream, obspy.Trace, dascore.Patch or dascore.BaseSpool
        What to make the spool of, or a list of these.

    Returns
    -------
    Spool
        The patches.

    Raises
    ------
    seis.exceptions.FormatError
        If no reader knows the format of a file. ObsPy or DASCore may read
        it: ``seis.spool(seis.read(path))``,
        ``seis.spool(dascore.spool(path))``.
    FileNotFoundError
        If there is no such file.

    Examples
    --------
    ```python
    import seis

    spool = seis.spool("2024.001.mseed")
    patch = spool[0]
    ```
    """
    if isinstance(obj, Spool):
        return obj
    if isinstance(obj, Patch):
        return Spool([obj])
    if isinstance(obj, str | os.PathLike):
        return _read([obj])
    for module, names, make in (
        ("obspy", ("Stream",), Spool.from_obspy),
        ("obspy", ("Trace",), lambda trace: Spool([Patch.from_obspy(trace)])),
        ("dascore", ("BaseSpool",), Spool.from_dascore),
        ("dascore", ("Patch",), lambda patch: Spool([Patch.from_dascore(patch)])),
    ):
        # an object of a package that is not imported cannot exist
        package = sys.modules.get(module)
        if package and isinstance(obj, tuple(getattr(package, n) for n in names)):
            return make(obj)
    if not isinstance(obj, Iterable) or isinstance(obj, bytes):
        raise TypeError(
            f"cannot make a spool of {type(obj).__name__}; give a path, patches, "
            "an ObsPy stream or a DASCore spool"
        )
    items = list(obj)
    if items and all(isinstance(item, str | os.PathLike) for item in items):
        return _read(items)
    return Spool(patch for item in items for patch in spool(item))


def _read(paths: list) -> Spool:
    """The spool of these files."""
    paths = [os.path.expanduser(os.fspath(path)) for path in paths]
    for path in paths:
        if os.path.isdir(path):
            raise ValueError(
                f"{path} is a directory; give its files, as "
                "seis.spool(sorted(pathlib.Path(folder).glob('*.mseed')))"
            )
        open(path, "rb").close()  # a missing file is refused by its name
    return Spool._of(_bindings.Spool.read(paths))
