"""The spool."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING

from seis._patch import _convert, _memory, _write
from seis._patch._patch import Patch, _writer
from seis._patch._processing import Processing, _restored
from seis._seis import patch as _bindings
from seis.citations import cite
from seis.citations._bib import OBSPY
from seis.warnings import FileSkippedWarning, MissingWaveformWarning

if TYPE_CHECKING:
    import pandas as pd


@cite(*OBSPY, "virtanen2020")
class Spool(Processing):
    """
    Patches in order, to select from, join and iterate over.

    It has the names and the semantics of DASCore's spool. A spool never
    changes: each method returns a new one. Use `seis.spool()` to open files.

    The processing methods are those of `seis.Patch`, for every patch. They
    check their arguments and return at once; no samples are read. What
    uses the samples of a patch reads and computes them then: its
    `seis.Patch.data`, a picker or another function of seis that takes the
    spool, `write()` and `load()`. The spool does not keep them: a loop
    computes and holds one patch at a time, one of a single channel on one
    core, and a second loop computes them again. ``for patch in spool.load():``
    computes all patches first, on all cores, and holds them all. On
    ``spool.set_backend("numpy")`` each step computes when it is called.

    An error says which patch it is about. What depends on the samples, such
    as a file that cannot be read, is met when they are used.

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
        print(abs(patch.data).max())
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
        patches = step(self, *args, **kwargs)
        return Spool._of(self._raw.holding([patch._raw for patch in patches]))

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
            ``channel``, ``sampling_rate`` (Hz), ``time_min`` (of its first
            sample, ``datetime64[ns]``), ``time_max`` (of its last),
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
            ``sampling_rate`` (Hz), ``time_min`` and ``time_max``
            (``datetime64[ns]``) and ``duration`` (s), the time without
            samples: 0.03 where 3 samples are missing at 100 Hz, and negative
            for an overlap: -0.03 where 3 samples are there twice. The two
            times are the last sample before a gap and the first one after it,
            or the first and the last sample of an overlap.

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
            coordinate a range, and for one of text a label, a pattern, or
            a list or array of labels; for an attr its value, a pattern, or
            a list or array of values. A name that some patch holds as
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

    def chunk(
        self, *, overlap=None, keep_partial=False, align=False, conflict="raise", **dims
    ) -> Spool:
        """
        Join the patches that follow one another, or cut them to a length.

        Patches join where the next one starts within a fifth of a step of
        where the last one ends, as DASCore's do. Evenly spaced labels get one
        even spacing from the first one on, so they move a little: times by at
        most one step, other labels by at most a fifth of one (and by what
        float32 labels are rounded). A patch that would need more than that
        starts another one, as a cable's section with another channel spacing
        does. Labels that are not evenly spaced join as they are.

        Where patches have station codes (network, station, location and
        channel), each channel joins along ``time`` with its own next piece,
        whichever channels the patches hold beside it: a patch is cut where
        some of its channels have another next piece than the others. The
        pieces must have one sampling rate, that which their files state
        (``sample_rate``): where the clock of the digitizer drifts, their
        steps may differ, as far as the times allow. Patches with one code for
        several channels, as a cable's, join as a whole where all their
        channels are the same.

        Chunk before processing, so that filters see no seams: patches with a
        processing step that waits are refused.

        Parameters
        ----------
        **dims
            The dimension and the length of the new patches, in seconds along
            time and in the units of the coordinate along others, or with its
            units, as ``time=(1, "h")``. ``time=None`` gives one patch for
            each stretch without gaps. Lengths count from the first sample of
            each stretch, unless `align` is set.
        overlap : float or tuple, optional
            How far each patch reaches into the one before it, as the length
            is given. A negative one leaves samples out between them.
        keep_partial : bool
            Whether to keep the end of a stretch that does not fill a patch,
            as a shorter one, and with `align` its start too. The default
            leaves them out.
        align : bool
            Whether patches start at whole multiples of the time from one to
            the next (the length less the `overlap`), counted from 1970-01-01
            (UTC): hours on the hour, 10 s at 0, 10, 20 s. So those of
            different channels cover the same times, whatever gaps they have.
            A sample up to a hundredth of the sampling interval before such a
            time counts as on it.
            Along another dimension the multiples count from 0.
        conflict : {"raise", "drop", "keep_first"}
            What to do with an attr in which the parts differ: refuse, leave
            it out, or keep that of the first part.

        Returns
        -------
        Spool
            The new patches, channel by channel. Samples of one channel that
            overlap in the parts are kept once. Patches of different dtypes or
            dimensions stay apart, as do those whose channels differ in
            another coordinate, such as ``distance``, or whose attrs say that
            they are of another kind (such as ``tag`` and
            ``data_category``). Patches without samples are left out.

        Raises
        ------
        ValueError
            If a processing step waits, or if patches that follow one another
            differ in another attr and `conflict` is ``"raise"``. Also if
            patches overlap along another dimension than time: `concatenate()`
            puts the spectra of several events, which all count from 0, in one
            patch. Cut sections of a cable that overlap with `select()` first.

        Examples
        --------
        ```python
        joined = spool.chunk(time=None)
        hours = spool.chunk(time=3600, overlap=60, keep_partial=True)
        same_hours = spool.chunk(time=3600, align=True)
        ```
        """
        if len(dims) != 1:
            raise TypeError("chunk takes one dimension, as chunk(time=None)")
        ((dim, length),) = dims.items()
        length = None if length is ... else length
        how = overlap, keep_partial, align, conflict
        return Spool._of(self._raw.merge(dim, length, *how))

    def concatenate(self, *, conflict="raise", **dims) -> Spool:
        """
        Join patches side by side, as those of several stations into one.

        Patches join where all their other coordinates are the same, such as
        the times of `chunk()` with ``align=True``. Times are the same where
        the samples of two patches lie within a hundredth of the sampling
        interval of each other, from the first to the last: the patches get
        the times of the first of them in the spool, and their samples stay
        as they are. No samples are read, and processing steps that wait go
        on waiting.

        Parameters
        ----------
        conflict : {"raise", "drop", "keep_first"}
            What to do with an attr in which the parts differ: refuse, leave
            it out, or keep that of the first part.
        **dims
            The dimension to join along, which the patches have, and the most
            patches to put in one, None for all.

        Returns
        -------
        Spool
            The new patches. Along text, such as SEED ids, the parts are in
            the order of the spool, along others in that of their labels.
            Patches whose attrs say that they are of another kind (such as
            ``tag`` and ``data_category``) stay apart, as in `chunk()`.

        Warns
        -----
        MissingWaveformWarning
            For channels whose samples lie between those of the others, as
            their clock is off or runs at another rate. They get patches of
            their own.

        Examples
        --------
        ```python
        hours = spool.chunk(time=3600, align=True).concatenate(seed_id=None)
        ```
        """
        if len(dims) != 1:
            raise TypeError(
                "concatenate takes one dimension, as concatenate(seed_id=None)"
            )
        self._along("concatenate", dims)
        ((dim, count),) = dims.items()
        out = Spool._of(self._raw.concatenate(dim, count, conflict))
        from seis.core import _contents

        _contents.warn_between(out, dim)
        return out

    def update(self) -> Spool:
        """
        Look for new, changed and removed files in the spool's directory.

        Returns
        -------
        Spool
            The spool of the directory as it is now. Only new and changed
            files are opened. A spool that is not of a directory is returned
            as it is.

        Raises
        ------
        ValueError
            If the spool was made from that of a directory, by a selection, a
            slice, `chunk()`, a processing step or `load()`: update the spool
            of the directory, and make this one of it again.

        Examples
        --------
        ```python
        archive = seis.spool("archive").update()
        ```
        """
        return _made(self._raw.update())

    def load(self) -> Spool:
        """
        Read and compute the samples of every patch, and hold them.

        Returns
        -------
        Spool
            The same patches in memory, on the same `backend`.

        Raises
        ------
        MemoryError
            If the samples, and the steps that make them, take more than
            the free memory. None is read then.

        Examples
        --------
        ```python
        held = seis.spool(["day1.mseed", "day2.mseed"]).load()
        ```
        """
        return Spool._of(_memory.load(self))

    def write(
        self, path, file_format: str, file_version=None, *, name=None, **options
    ) -> None:
        """
        Write the patches to a file each in a folder, or all to one file.

        Where `path` is a folder, each patch goes to a file there, a few at a
        time as the free memory allows. One that cannot be written, as its
        samples cannot be read or the format does not hold them, is left out,
        and a warning lists these at the end. No file is written over: where
        one of the files is there, none is written.

        A `path` that is not there is a folder where it has no extension,
        where `name` is given or where the format is SAC, and is made. Any
        other `path` is one miniSEED file of every patch, in order, which
        replaces a file that is there once it is complete.

        The patches of a directory, and what is made of them, are not written
        into that directory: its next `update()` would take the new files for
        recordings, and `chunk()` would join them with the others.

        Parameters
        ----------
        path : str or path
            The folder, as in ``"archive"``, or the file, as in
            ``"days.mseed"``.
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
        spool.write("days.mseed", "MSEED")  # one file
        spool.write("days", "MSEED")  # a file for each patch
        band = spool.pass_filter(time=(1.0, 10.0))
        band.write("filtered", "MSEED", name="{station}/{index:04d}.mseed")
        sds = "{network}.{station}.{location}.{channel}.D.{time_min:%Y.%j}"
        spool.write("archive", "MSEED", name=sds)
        ```
        """
        writer = _writer(file_format, file_version, options)
        path = os.path.expanduser(path)
        folder = name is not None or writer.one_channel or os.path.isdir(path)
        new = not os.path.splitext(path)[1] and not os.path.exists(path)
        if folder or new:
            _write.write_folder(self, path, writer, name)
        else:
            _write.outside(self._raw.root, [path])
            self._raw.write(path, writer)

    def to_dascore(self):
        """
        Convert to a DASCore spool, which needs DASCore installed.

        Returns
        -------
        dascore.BaseSpool
            The spool of the patches, all read and computed into memory.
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
        MissingWaveformWarning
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
        what they are read from and the steps since. Only what
        `remove_response()` makes is read and computed for it."""
        if not isinstance(other, Spool):
            return NotImplemented
        return len(self) == len(other) and all(
            a._equals(b, read=False) for a, b in zip(self, other, strict=True)
        )

    __hash__ = None  # holds patches

    def __reduce__(self):
        return _restored, (Spool, (list(self),), self.backend)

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

    A directory gives the patches of every file under it, in order of time.
    The first call opens all files and keeps an index of them in the
    directory (``.dasrust_index_rust.sqlite3``), or in the user's cache
    folder where the directory cannot be written. Later calls look for files
    that are new, changed or gone, 0.1 s for 10,000 files on a local disk,
    and open only those; a spool that you hold does so with
    `seis.Spool.update()`. The patches are made from the index too: a file is
    opened when its samples are used, and before that only the first of each
    distinct set of channels (and one more where files hold a single patch).
    A file that has changed since it was indexed is refused when its samples
    are used. Files that are no waveforms are left out.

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
        What to make the spool of, or a list of these: the path of a file or
        of a directory, which goes alone.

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
        If there is no such file or directory.
    ValueError
        If the index of a directory is unfinished or out of date, and cannot
        be written.

    Warns
    -----
    FileSkippedWarning
        For files without waveforms, of a directory when it is indexed.
    MissingWaveformWarning
        For channels of a miniSEED file in an encoding that is not read
        (Steim-3), of a directory when it is indexed, and for ObsPy's traces
        of log channels (`Spool.from_obspy()`): they are left out. The log
        channels of a file are left out without a warning.

    Examples
    --------
    ```python
    import seis

    spool = seis.spool("2024.001.mseed")
    patch = spool[0]
    day = seis.spool("archive").select(time=("2024-01-01", "2024-01-02"))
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
        path = os.path.expanduser(os.fspath(obj))
        if os.path.isdir(path):
            return _made(_bindings.Spool.open(os.path.abspath(path)))
        return _read([path])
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
            "an ObsPy stream or a DASCore spool (seis.Patch.from_timeseries() makes "
            "a patch of an array)"
        )
    items = list(obj)
    if items and all(isinstance(item, str | os.PathLike) for item in items):
        return _read(items)
    return Spool(patch for item in items for patch in _spool(item, skipped))


def _made(raw: _bindings.Spool) -> Spool:
    """The spool of files, with a warning of those that it is without and one
    of those with channels that it is without, where they were just looked
    at."""
    if files := raw.left_out():
        from seis.core import _warn

        whole = [f"{path} ({why})" for path, why, partly in files if not partly]
        what = "left out, as seis reads no waveforms from them"
        _warn.warn_events(FileSkippedWarning, what, whole, noun="file(s)")
        parts = [f"{path} ({why})" for path, why, partly in files if partly]
        what = "read without the channels that seis cannot decode"
        _warn.warn_events(MissingWaveformWarning, what, parts, noun="file(s)")
    return Spool._of(raw)


def _read(paths: list) -> Spool:
    """The spool of these files."""
    paths = [os.path.expanduser(os.fspath(path)) for path in paths]
    for path in paths:
        if os.path.isdir(path):
            raise ValueError(
                f"{path} is a directory, which goes alone: seis.spool({path!r})"
            )
        open(path, "rb").close()  # a missing file is refused by its name
    return _made(_bindings.Spool.read(paths))
