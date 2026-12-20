"""The spool."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING

from seis._patch import _convert, _write
from seis._patch._patch import Patch, _writer
from seis._patch._processing import Processing
from seis._seis import patch as _bindings
from seis.citations import cite
from seis.citations._bib import OBSPY

if TYPE_CHECKING:
    import pandas as pd


@cite(*OBSPY, "virtanen2020")
class Spool(Processing):
    """
    Patches in order, to select from, join and iterate over.

    It has the names and the semantics of DASCore's spool. A spool never
    changes: each method returns a new one. The samples of patches from
    files are read when a patch's `seis.Patch.data` is first used. Use
    `seis.spool()` to open files.

    The processing methods are those of `seis.Patch`, for every patch. An
    error says which patch it is about.

    Parameters
    ----------
    patches : iterable of Patch
        The patches.

    Examples
    --------
    ```python
    import seis

    spool = seis.spool(["day1.mseed", "day2.mseed"])
    anmo = spool.select(station="ANMO").chunk(time=None)
    for patch in anmo.detrend("time").pass_filter(time=(1.0, 10.0)):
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

    def _run(self, step: _bindings.Step) -> Spool:
        return Spool._of(self._raw.run(step))

    def _of_channels(self, step: Callable, *args, **kwargs) -> Spool:
        return Spool(step(self, *args, **kwargs))

    def get_channels(self) -> pd.DataFrame:
        """
        List the channels, without reading samples.

        A channel is told by its codes and its sampling rate. Rates of a
        channel that are the same to 1 part in 100,000, as a digitizer that
        measures its rate states them, are one: that of most records. The
        channels of a patch that have the same codes, or none, as a cable's,
        have one row together. Two cables are told apart as by `chunk()`, by the
        labels of their channels, such as their distances.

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
            an attr is looked up among the attrs of every patch. One that
            no patch holds is an error, unless the spool is empty.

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
        evenly spaced coordinate from its first label, so labels move a
        little: times by at most one interval. A patch that would need more
        than that starts another one.

        Where patches have station codes (network, station, location and
        channel), each channel joins along ``time`` with its own next piece,
        whichever channels the patches hold beside it: a patch is cut where
        some of its channels have another next piece than the others. The
        pieces must have one sampling rate, that which their files state
        (``sample_rate``): where the clock of the digitizer drifts, their
        steps may differ, as far as the times allow. The numbers of
        ``channel`` only count the channels of a file, and the joined patch
        has those of its first part. Patches with one code for several
        channels, as a cable's, join as a whole where all their channels are
        the same.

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
            another coordinate, such as ``distance``, or whose attrs say that
            they are of another kind (such as ``tag`` and
            ``data_category``). Patches without samples are left out.

        Raises
        ------
        ValueError
            If patches that follow one another differ in another attr. The parts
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

    def load(self) -> Spool:
        """
        Read and compute the samples of every patch, and hold them.

        Returns
        -------
        Spool
            The same patches in memory.

        Raises
        ------
        MemoryError
            If the samples take more than the free memory. None is read
            then.

        Examples
        --------
        ```python
        held = seis.spool(["day1.mseed", "day2.mseed"]).load()
        ```
        """
        _write.fitting(list(self), "the patches")
        return Spool._of(self._raw.load())

    def write(
        self, path, file_format: str, file_version=None, *, name=None, **options
    ) -> None:
        """
        Write the patches to a file each in a folder, or all to one file.

        Where `path` is a folder, or `name` is given, each patch goes to a
        file there, a few at a time as the free memory allows. One that
        cannot be written, as its samples cannot be read or the format does
        not hold them, is left out, and a warning lists these at the end. No
        file is written over: where one of the files is there, none is
        written.

        Any other `path` is one miniSEED file of every patch, in order,
        which replaces a file that is there once it is complete.

        Parameters
        ----------
        path : str or path
            The folder, made where it is not there and `name` is given or the
            format is SAC; or the file.
        file_format : {"MSEED", "SAC"}
            The format. SAC holds one channel a file, so it needs a folder,
            where each channel of a patch has a file.
        file_version : int, optional
            That of `seis.Patch.write()`.
        name : str or callable, optional
            The name of each file. Text is a format over these fields of the
            patch, as in ``"{network}/{station}/{time_min:%Y.%j}.mseed"``:

            - ``network``, ``station``, ``location`` and ``channel``: the
              codes, each empty where the channels of the patch do not share
              it.
            - ``time_min`` and ``time_max``: the first and the last time,
              with the formats of ``strftime``.
            - ``index``: the place of the patch in the spool, from 0.
            - Every attr, empty where the patch does not have it.

            A ``/`` makes folders. Or a function that gets the patch and
            returns the name. Either way the name is taken as it is, so it
            states its extension. Where two patches have one name, the later
            one gets a number, as in ``day_1.mseed``. The default is
            ``"{network}.{station}.{location}.{channel}__{time_min:%Y-%m-%dT%H-%M-%S}"``
            and the extension of the format, ``.mseed`` or ``.sac``.
        **options
            Those of `seis.Patch.write()`.

        Examples
        --------
        ```python
        spool.write("days.mseed", "MSEED")
        band = spool.pass_filter(time=(1.0, 10.0))
        band.write("filtered", "MSEED", name="{station}/{index:04d}.mseed")
        sds = "{network}.{station}.{location}.{channel}.D.{time_min:%Y.%j}"
        spool.write("archive", "MSEED", name=sds)
        ```
        """
        writer = _writer(file_format, file_version, options)
        path = os.path.expanduser(path)
        if name is not None or writer.one_channel or os.path.isdir(path):
            _write.write_folder(self, path, writer, name)
        else:
            self._raw.write(path, writer)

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
        stream : obspy.Stream or obspy.Trace
            The stream.

        Returns
        -------
        Spool
            One patch for each trace (`seis.Patch.from_obspy()`), or for each
            part between the gaps (masked samples) of one.

        Raises
        ------
        ValueError
            For a trace that no patch can hold, by its codes.

        Warns
        -----
        ChannelSkippedWarning
            For log channels, which are left out: traces of text, or with a
            sampling rate of 0 Hz.
        """
        skipped: list[str] = []
        out = cls(_convert.patches_of(Patch, stream, skipped))
        _convert.warn_skipped(skipped)
        return out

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


@cite(*OBSPY, "virtanen2020")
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
    file states or, where its last record ends more than a fifth of a sample
    off that (the clock of the digitizer drifts, or was set), the even step
    from there to the end of its last record. The drift is spread evenly, so
    after a jump, labels in between can be off by part of a sample.
    ``sample_rate`` stays the rate that the file states, and is what tells a
    channel and what filters, windows and pickers go by.

    A trace of ObsPy's with gaps (masked samples) becomes a patch for each part
    between them.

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
        it: ``seis.spool(obspy.read(path))``,
        ``seis.spool(dascore.spool(path))``.
    FileNotFoundError
        If there is no such file.

    Warns
    -----
    ChannelSkippedWarning
        For ObsPy's traces of log channels, which are left out
        (`Spool.from_obspy()`).

    Examples
    --------
    ```python
    import seis

    spool = seis.spool("2024.001.mseed")
    patch = spool[0]
    ```
    """
    skipped: list[str] = []
    out = _spool(obj, skipped)
    _convert.warn_skipped(skipped)
    return out


def _spool(obj, skipped: list[str]) -> Spool:
    """The spool of ``obj``; the ids of the log channels left out go to
    ``skipped``."""
    if isinstance(obj, Spool):
        return obj
    if isinstance(obj, Patch):
        return Spool([obj])
    if isinstance(obj, str | os.PathLike):
        return _read([obj])
    for module, names, make in (
        (
            "obspy",
            ("Stream", "Trace"),
            lambda st: Spool(_convert.patches_of(Patch, st, skipped)),
        ),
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
    return Spool(patch for item in items for patch in _spool(item, skipped))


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
