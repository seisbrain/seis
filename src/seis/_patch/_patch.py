"""The patch."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping

import numpy as np

from seis._patch import _convert, _memory
from seis._patch._coords import Coord, Coords, _named
from seis._patch._processing import Processing, _restored
from seis._seis import patch as _bindings
from seis.citations import cite
from seis.citations._bib import OBSPY

#: The attrs two patches must share to be equal, as DASCore's; one that a
#: patch lacks is empty. The units of the samples are compared as units.
_COMPARED = ("data_type", "data_category", "acquisition_key", "tag")


@cite(*OBSPY, "virtanen2020")
class Patch(Processing):
    """
    An array of samples with the coordinates that label its dimensions.

    A patch holds the recording of one or many sensors: a trace, a network
    over the same time window, a distributed acoustic sensing (DAS) array,
    or any number of dimensions. It has the names and the semantics of
    DASCore's ``Patch``. A patch never changes: each method returns a new
    one, which shares the samples where it can.

    Parameters
    ----------
    data : array_like
        The samples: float32, float64, an integer type, complex64 or
        complex128. A numpy array is read where it lies, without a copy and
        without changing its flags. The patch therefore sees every later
        change to the array. Do not
        change or resize it, or close the file or the shared memory it maps,
        while the patch or anything made from it is in use: what is then
        read may be wrong, or crash Python. Else give a copy
        (``x.copy()``).
    coords : mapping
        The coordinate of each dimension by name: its labels, or a
        coordinate from `seis.get_coord()`. A coordinate that lies along a
        dimension of another name is given with it, as ``"depth":
        ("distance", [10.0, 12.0])``. A dimension without a coordinate
        has no labels. Text comes back as pyarrow string arrays and times
        as ``datetime64[ns]``. `from_timeseries()` makes those of channels
        with SEED ids.
    dims : sequence of str
        The name of each axis of `data`.
    attrs : mapping, optional
        Metadata of the whole patch: text, numbers, bools, times, None and
        lists of them. ``data_units`` holds the units of the samples.

    Examples
    --------
    ```python
    import numpy as np
    import seis

    patch = seis.Patch(
        np.random.default_rng(0).normal(size=(2, 1000)),
        coords={
            "distance": seis.get_coord([0.0, 250.0], units="m"),
            "time": seis.get_coord(start="2024-01-01", step=0.01, shape=1000),
            "depth": ("distance", [10.0, 12.0]),
        },
        dims=("distance", "time"),
        attrs={"data_units": "m/s"},
    )
    near = patch.select(distance=(0, 100), time=("2024-01-01T00:00:02", None))
    ```
    """

    __slots__ = ("_coords", "_raw")
    _raw: _bindings.Patch
    _coords: Coords | None

    def __init__(self, data, coords, dims, attrs=None):
        rows = data if isinstance(data, list | tuple) else [data]
        if any(map(np.ma.isMaskedArray, rows)):
            raise ValueError("data: masked samples are not supported; fill them first")
        data = np.asarray(data)
        dims = (dims,) if isinstance(dims, str) else tuple(dims)
        if len(dims) != data.ndim:
            raise ValueError(f"dims: {len(dims)} names for {data.ndim} dimensions")
        if len(set(dims)) != len(dims):
            raise ValueError(f"dims: {dims} names one dimension twice")
        named = _named(coords or {}, dims, data.shape)
        self._raw = _bindings.Patch.make(data, list(dims), named, dict(attrs or {}))
        self._coords = None

    @classmethod
    def _of(cls, raw: _bindings.Patch) -> Patch:
        patch = object.__new__(cls)
        patch._raw = raw
        patch._coords = None
        return patch

    @property
    def data(self) -> np.ndarray:
        """The samples: a read-only numpy array over the patch's memory.
        Where they were not there yet, they are read from the file, or
        computed by the steps that waited, and then kept."""
        return self._raw.data

    @property
    def dims(self) -> tuple[str, ...]:
        """The name of each axis."""
        return self._raw.dims

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of samples along each dimension."""
        return self._raw.shape

    @property
    def ndim(self) -> int:
        """The number of dimensions."""
        return len(self._raw.dims)

    @property
    def size(self) -> int:
        """The number of samples."""
        return int(np.prod(self._raw.shape, dtype=np.int64))

    @property
    def dtype(self) -> np.dtype:
        """The dtype of the samples."""
        return np.dtype(self._raw.dtype)

    @property
    def coords(self) -> Coords:
        """
        The coordinates by name, a read-only mapping. Its ``dim_map`` gives
        the dimensions each lies along.
        """
        if self._coords is None:
            self._coords = Coords(self._raw)
        return self._coords

    @property
    def attrs(self) -> Mapping:
        """The metadata of the whole patch, a read-only mapping."""
        return self._raw.attrs

    def get_coord(self, name: str) -> Coord:
        """
        Return a coordinate by name.

        Parameters
        ----------
        name : str
            Its name.

        Returns
        -------
        Coord
            The coordinate.
        """
        return Coord._of(self._raw.coord(name))

    def get_array(self, name: str | None = None):
        """
        Return the labels of a coordinate, or the samples.

        Parameters
        ----------
        name : str, optional
            The coordinate; the samples without one.

        Returns
        -------
        numpy.ndarray or pyarrow.Array
            A read-only numpy array, or the pyarrow string array of text
            labels. Times are ``datetime64[ns]``.
        """
        return self.data if name is None else self._raw.coord(name).labels

    def get_axis(self, dim: str) -> int:
        """
        Return the axis of a dimension.

        Parameters
        ----------
        dim : str
            Its name.

        Returns
        -------
        int
            The axis of `data` it names.
        """
        if dim not in self.dims:
            raise ValueError(f"dim: {dim!r} is not one of {self.dims}")
        return self.dims.index(dim)

    def select(self, *, samples: bool = False, **queries) -> Patch:
        """
        Select the part of the patch within ranges of its coordinates.

        Parameters
        ----------
        samples : bool, default False
            Whether `queries` count samples rather than labels: an int, a
            ``(start, stop)`` as a Python slice counts them, or an array of
            ints.
        **queries
            What to keep of each coordinate by name. Numbers and times: a
            ``(start, stop)`` range with both ends kept, None for an open
            end; times as ``datetime64``, ``datetime``, ``UTCDateTime``,
            text or seconds since 1970. Text: a label, a pattern with
            ``*``, ``?`` or ``[...]``, or a list of them. Any of them: an
            array of labels, which keeps those that it holds, in the order
            of the patch, or a mask with a bool for each label. A list of
            two numbers is a range: give labels as an array.

        Returns
        -------
        Patch
            The selection, over the same memory where it is one block.

        Examples
        --------
        ```python
        patch.select(time=("2024-01-01T00:00:02", "2024-01-01T00:00:04"))
        patch.select(station="AN*", channel=["BHN", "BHE"])
        patch.select(seed_id="IU.ANMO.*")
        patch.select(distance=np.array([0.0, 30.0, 70.0]))
        patch.select(distance=patch.get_array("distance") % 100 == 0)
        patch.select(time=(0, 100), samples=True)
        ```
        """
        return Patch._of(self._raw.select(queries, samples))

    def transpose(self, *dims: str) -> Patch:
        """
        Reorder the dimensions.

        Parameters
        ----------
        *dims : str
            The dimensions in their new order, ``...`` for those not named.
            Without any, their order is reversed.

        Returns
        -------
        Patch
            The same samples, not copied.
        """
        named = ["..." if d is ... else d for d in dims]
        return Patch._of(self._raw.transpose(named))

    def update_attrs(self, **attrs) -> Patch:
        """
        Set attrs, leaving the others.

        Parameters
        ----------
        **attrs
            The values by name.

        Returns
        -------
        Patch
            The patch with the new attrs, over the same samples.

        Raises
        ------
        ValueError
            For the name of a coordinate, such as ``station``, whose labels an
            attr does not change.
        """
        for name in attrs:
            if name in self.coords:
                on = ", ".join(self.coords.dim_map[name]) or "the patch"
                raise ValueError(
                    f"update_attrs: {name} is a coordinate of {on}, not an attr: "
                    "make a new patch, seis.Patch(data, coords, dims, attrs), or "
                    "change it in the ObsPy stream of patch.to_obspy()"
                )
        return Patch._of(self._raw.update_attrs(attrs))

    def update(self, data) -> Patch:
        """
        Put other samples in the place of these.

        Parameters
        ----------
        data : array_like
            The samples, of the shape of the patch. Make them of `data`, which
            is read-only itself.

        Returns
        -------
        Patch
            The new samples with the coordinates and the attrs of this patch:
            also its ``data_units``, which `update_attrs()` changes.

        Raises
        ------
        ValueError
            For samples of another shape, whose coordinates are not known.

        Examples
        --------
        ```python
        clipped = patch.update(data=np.clip(patch.data, -1e-3, 1e-3))
        ```
        """
        if np.shape(data) != self.shape:
            raise ValueError(
                f"data: shape {np.shape(data)} for a patch of {self.shape}; give "
                "samples of another shape their coordinates with "
                "seis.Patch(data, coords, dims, attrs)"
            )
        # (`data_id` names the samples there were)
        attrs = {name: v for name, v in self.attrs.items() if name != "data_id"}
        return Patch(data, self.coords, self.dims, attrs)

    def load(self) -> Patch:
        """
        Read and compute the samples now, where they are not there yet.

        A patch keeps what a step that waits made of it, once something has
        used its samples, also something made of it (by `select()`, say, or
        another step). What is made of a patch whose samples are in a file
        reads them for itself: load such a patch first to use it several
        times.

        Returns
        -------
        Patch
            The patch, with its samples in memory. Its next steps compute at
            the call (`backend` is ``"numpy"``).

        Raises
        ------
        MemoryError
            If the samples take more than the free memory.
        """
        _memory.fitting([self], "parts of the patch")
        return Patch._of(self._raw.load())

    def _run(self, step: _bindings.Step) -> Patch:
        return Patch._of(self._raw.run(step))

    def _of_channels(self, step: Callable, *args, **kwargs) -> Patch:
        (patch,) = step([self], *args, **kwargs)
        return patch

    def write(self, path, file_format: str, file_version=None, **options) -> None:
        """
        Write the patch to a miniSEED or SAC file.

        The file holds the samples, the times and the codes of the channels
        (``network``, ``station``, ``location``, ``channel``), from the
        coordinates or the attrs of these names, and no other. The patch has
        the dimensions ``seed_id`` and ``time``, or ``time`` alone: channels
        that only have numbers, or places along a cable, are refused. A sample is
        written within a hundredth of a sampling interval of its time, or a
        microsecond where that is more. What the format cannot hold so raises
        an error that says so, unless an option rounds it. A file that is
        there is replaced, only once the new one is complete.

        The times of a clock that drifted are read back within a fifth of a
        sample from miniSEED 2, and closer from version 3.

        Parameters
        ----------
        path : str or path
            The file. For SAC, which holds one channel, also a folder, made
            if it is not there (a path without an extension is one): each
            channel goes to a file there named by its codes,
            ``NET.STA.LOC.CHA.sac``. Such a folder holds one record for each
            channel: the next record of one replaces it.
        file_format : {"MSEED", "SAC"}
            The format.
        file_version : int, optional
            2 (the default) or 3 for miniSEED, 6 (the default) or 7 for SAC.
            ObsPy reads the defaults only, `seis.spool()` all.
        **options
            For miniSEED ``encoding`` of integers (``"STEIM1"``,
            ``"STEIM2"``, ``"INT32"``; without it STEIM2, or INT32 where the
            samples differ by too much for that), ``record_length`` (bytes,
            4096 by default) and ``publication_version``. For SAC
            ``round_samples=True``, to round to float32 what it does not
            hold, as the float64 samples of most results. For both
            ``round_times=True``, to write times up to half a sample off.

        Examples
        --------
        ```python
        patch.write("day.mseed", "MSEED", record_length=512)
        patch.write("folder", "SAC", round_samples=True)
        ```
        """
        writer = _writer(file_format, file_version, options)
        path = os.path.expanduser(path)
        if writer.one_channel and not os.path.splitext(path)[1]:
            os.makedirs(path, exist_ok=True)
        self._raw.write(path, writer)

    def to_dascore(self):
        """
        Convert to a DASCore patch, which needs DASCore installed.

        Returns
        -------
        dascore.Patch
            The patch, over the same samples.
        """
        return _convert.to_dascore(self)

    @classmethod
    def from_dascore(cls, patch) -> Patch:
        """
        Make a patch of a DASCore patch.

        Parameters
        ----------
        patch : dascore.Patch
            The patch.

        Returns
        -------
        Patch
            The same samples, coordinates and attrs.
        """
        return _convert.from_dascore(cls, patch)

    def to_xarray(self):
        """
        Convert to an xarray array (``pip install xarray``).

        Returns
        -------
        xarray.DataArray
            The same samples (read-only), coordinates and attrs. Units are
            in the attribute ``units`` of the array and of each coordinate,
            ``data_units`` included. A coordinate there is its labels alone:
            back in seis, the step of times is found again from them, as
            closely as their nanoseconds tell. Labels that lie along no
            dimension, such as what `idft()` and `istft()` need, have no
            place there and are left out.
        """
        return _convert.to_xarray(self)

    @classmethod
    def from_xarray(cls, array) -> Patch:
        """
        Make a patch of an xarray array.

        Parameters
        ----------
        array : xarray.DataArray
            The array. Its samples are copied, unless they are read-only.
            Its ``units`` become ``data_units``, and text that labels the
            whole array, such as the station of ``array.isel(seed_id=0)``,
            becomes an attr.

        Returns
        -------
        Patch
            The patch.
        """
        return _convert.from_xarray(cls, array)

    def to_obspy(self):
        """
        Convert to an ObsPy stream, one trace for each channel.

        The patch needs an evenly sampled ``time`` and at most one other
        dimension. The codes are read from the coordinates ``network``,
        ``station``, ``location`` and ``channel`` along that
        dimension, else from the attrs of those names. The labels of a
        ``distance`` dimension become ``stats.distance``, in metres. What
        `seis.waveform.trim_to()` gave a window (``reference_time`` and the
        labels with it) becomes ``stats.window``.

        Returns
        -------
        obspy.Stream
            Traces with their own copies of the samples. Their sampling rate is
            that of the times. Where the clock of a digitizer drifted in a
            file, that is not quite the rate the file states
            (``attrs["sample_rate"]``), so ObsPy refuses to merge the traces of
            several such files: join the files first, with
            ``spool.chunk(time=None)``.
        """
        return _convert.to_obspy(self)

    @classmethod
    def from_timeseries(
        cls,
        data,
        *,
        start,
        step,
        units=None,
        channel=None,
        distance=None,
        coords=None,
    ) -> Patch:
        """
        Make a patch of evenly sampled time series, one for each channel.

        Parameters
        ----------
        data : array_like
            The samples: a row for each channel and time along the rows, or
            one series. They are read where they lie: see `seis.Patch`.
        start : time
            The time of the first sample: text, ``datetime64``,
            ``datetime``, ObsPy's ``UTCDateTime`` or seconds since 1970.
        step : number, fractions.Fraction or timedelta64
            The time from one sample to the next, in seconds.
        units : str, optional
            The units of the samples, such as ``"m/s"``: the attr
            ``data_units``.
        channel : array_like, optional
            What the channels are called: numbers, names or ids. Ids of the
            form ``NET.STA.LOC.CHA``, if all are, are the labels ``seed_id``,
            and their codes the coordinates ``network``, ``station``,
            ``location``, ``channel`` and ``source_id``, as in a patch of a
            miniSEED file. Without it the channels are 0, 1, 2 and so on.
        distance : array_like, optional
            Where each channel lies along a fibre or a line (m), or a
            coordinate in units of its own (`seis.get_coord`).
        coords : mapping, optional
            Other coordinates of the channels by name, as in
            ``{"station": ["A", "B"], "depth": 10.0}``: a label for each, or
            one for all.

        Returns
        -------
        Patch
            The patch, of the dimensions ``seed_id`` and ``time`` where
            `channel` gives ids, else ``channel`` and ``time``; or, where each
            channel has a ``distance`` and `channel` is not given,
            ``distance`` and ``time``, as patches of fibres have.

        Examples
        --------
        ```python
        import numpy as np
        import seis

        rng = np.random.default_rng(0)
        one = seis.Patch.from_timeseries(
            rng.normal(size=6000),
            start="2024-01-01",
            step=0.01,
            units="m/s",
            channel="IU.ANMO.00.BHZ",
        )
        fibre = seis.Patch.from_timeseries(
            rng.normal(size=(2000, 6000)),
            start="2024-01-01",
            step=0.001,
            distance=np.arange(2000),
        )
        ```
        """
        return _convert.from_timeseries(
            cls, data, start, step, units, channel, distance, coords
        )

    @classmethod
    def from_obspy(cls, trace) -> Patch:
        """
        Make a ``(seed_id, time)`` patch of an ObsPy trace.

        Parameters
        ----------
        trace : obspy.Trace or obspy.Stream
            The trace, or a stream whose traces all have the same start,
            sampling rate, number of samples and dtype, and no gaps (masked
            samples): `seis.Spool.from_obspy()` divides traces at theirs. The
            samples are copied, unless those of a single trace are read-only.

        Returns
        -------
        Patch
            The patch, as miniSEED files are read: one channel for each
            trace, labelled ``NET.STA.LOC.CHA`` along ``seed_id``, with the
            codes as the coordinates ``network``, ``station``, ``location``,
            ``channel`` and ``source_id``.
            Times are rounded to the nanosecond as ObsPy's are; those of
            files and of `seis.get_coord()` are rounded down, as DASCore's.
            The labels of a window (``stats.window`` with a
            ``reference_time``, as `to_obspy()` writes) are coordinates too.
            Other header fields are not kept, nor is the start of a trace
            without samples.
        """
        return _convert.from_obspy(cls, trace)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return np.array(self.data, dtype=dtype, copy=copy)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Patch):
            return NotImplemented
        return self._equals(other)

    def _equals(self, other: Patch, read: bool = True) -> bool:
        """Whether the two are equal. Without `read`, samples not read yet
        are compared by the id of what they are read from."""
        if not (
            self.dims == other.dims
            and self.shape == other.shape
            and self._raw.same_coords(other._raw)
            and self._same_attrs(other)
        ):
            return False
        ids = [p.attrs.get("data_id") for p in (self, other)]
        loaded = self._raw.is_loaded and other._raw.is_loaded
        if read or loaded or not any(ids):  # (what is read from a file has an id)
            return np.array_equal(self.data, other.data)
        return ids[0] == ids[1]

    def _same_attrs(self, other: Patch) -> bool:
        a, b = self.attrs, other.attrs
        units = (a.get("data_units"), b.get("data_units"))
        return all(
            (a.get(name) or "") == (b.get(name) or "") for name in _COMPARED
        ) and _bindings.same_units(*units)

    __hash__ = None  # holds arrays

    def __copy__(self) -> Patch:
        return self

    def __deepcopy__(self, memo) -> Patch:
        return self

    def __reduce__(self):
        coords = {
            name: (self.coords.dim_map[name], coord)
            for name, coord in self.coords.items()
        }
        args = (np.array(self.data), coords, self.dims, dict(self.attrs))
        return _restored, (Patch, args, self.backend)

    def __repr__(self) -> str:
        shape = ", ".join(
            f"{d}: {n}" for d, n in zip(self.dims, self.shape, strict=True)
        )
        rows = [f"<seis.Patch ({shape}) {self.dtype}>"]
        rows += [
            f"  {name}: {coord._summary()}"
            for name, coord in self.coords.items()
            if not name.startswith("_")
        ]
        hidden = ("history", "origin_id", "data_id")
        attrs = [
            f"{k}={v!r}"
            for k, v in self.attrs.items()
            if k not in hidden
            and not k.startswith("_")
            and v is not None
            and not (isinstance(v, str | tuple) and not v)
        ]
        if attrs:
            rows.append(f"  attrs: {', '.join(attrs)}")
        return "\n".join(rows)


def _writer(file_format: str, file_version, options: dict) -> _bindings.Writer:
    """The format to write and how."""
    formats = {"MSEED": _bindings.Writer.mseed, "SAC": _bindings.Writer.sac}
    make = formats.get(str(file_format).upper())
    if make is None:
        raise ValueError(
            f"file_format: {file_format!r} is not one of {', '.join(formats)}"
        )
    if file_version is not None:
        if not str(file_version).isdecimal():
            raise ValueError(f"file_version: {file_version!r} is no version")
        file_version = int(file_version)
    return make(file_version, **options)
