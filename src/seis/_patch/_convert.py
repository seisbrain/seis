"""Patches of arrays, and from and to DASCore, xarray and ObsPy, which are
imported only here, where a conversion asks for them."""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction

import numpy as np

from seis._optional import import_obspy
from seis._patch._coords import Coord, _of_grid, get_coord
from seis._seis import patch as _bindings
from seis.warnings import MissingWaveformWarning

#: The codes of a channel: the names of the coordinates that hold them, as the
#: readers of miniSEED and SAC give them, and ObsPy's in ``stats``.
CODES = ("network", "station", "location", "channel")

#: The units of each motion of the ground, as patches state them.
MOTION = {"displacement": "m", "velocity": "m/s", "acceleration": "m/s^2"}

#: What says where `seis.waveform.trim_to()` cut a window: the coordinates of
#: a patch, and the entries of ``stats.window`` of a trace.
WINDOW = ("reference_time", "offset", "event_id", "pick_id", "cluster")


def import_dascore():
    try:
        import dascore
    except ImportError as e:
        raise ImportError(
            "this conversion needs DASCore: pip install 'dascore>=1.0.0b1'"
        ) from e
    return dascore


def import_xarray():
    try:
        import xarray
    except ImportError as e:
        raise ImportError("this conversion needs xarray: pip install xarray") from e
    return xarray


def _kept(data) -> np.ndarray:
    """Samples another library holds: as they are if they are read-only
    (or masked, which a patch refuses), else a copy, since its objects are
    changed in place. A patch holds them in the machine's byte order."""
    data = np.asanyarray(data)
    native = data.dtype.newbyteorder("=")
    kept = data.dtype == native and not data.flags.writeable
    return data if kept else data.astype(native)


def _stacked(rows) -> np.ndarray:
    """The rows as one array: masked, which a patch refuses, where one is."""
    masked = any(np.ma.isMaskedArray(row) for row in rows)
    return (np.ma.stack if masked else np.stack)(rows)


def to_dascore(patch):
    dascore = import_dascore()
    coords = {
        name: (patch.coords.dim_map[name], _coord_to_dascore(dascore, coord))
        for name, coord in patch.coords.items()
    }
    return dascore.Patch(
        data=patch.data, coords=coords, dims=patch.dims, attrs=dict(patch.attrs)
    )


def _coord_to_dascore(dascore, coord: Coord):
    grid = coord._raw.grid
    if grid is None:
        return dascore.get_coord(**coord._request())
    *terms, phase = grid
    run = dascore.core.coords.Grid(*terms, phase=phase)
    return dascore.get_coord(runs=(run,), dtype=coord.dtype, units=coord.units)


def from_dascore(cls, patch):
    coords = {}
    for name, coord in patch.coords.coord_map.items():
        coords[name] = (patch.coords.dim_map[name], _coord_from_dascore(coord))
    # (an attr may hold units as a quantity, which has its text)
    text = import_dascore().units.get_quantity_str
    attrs = {
        name: text(value) if hasattr(value, "units") else value
        for name, value in patch.attrs.items()
    }
    return cls(_kept(patch.data), coords, patch.dims, attrs)


def _coord_from_dascore(coord) -> Coord:
    units = coord.unit_str
    if coord._partial:
        return get_coord(shape=coord.shape, units=units)
    dtype = np.dtype(coord.dtype)
    exact = dtype.kind in "iu" or dtype in ("M8[ns]", "m8[ns]")
    if exact and coord.evenly_sampled and len(coord.runs) == 1:
        (grid,) = coord.runs
        terms = (grid.origin, grid.step_num, grid.step_den, grid.count, grid.phase)
        return _of_grid(terms, dtype.str, units)
    return get_coord(coord.values, units=None if dtype.kind in "mM" else units)


def labelled(patch) -> tuple[dict, dict]:
    """The coordinates of a patch and its attrs as xarray and its files hold
    them: each coordinate as the dimensions it lies along, its labels (text as
    numpy's) and its own attrs, and the units of all under the name ``units``."""
    attrs = {k: v for k, v in patch.attrs.items() if v is not None}
    if "data_units" in attrs:  # (under xarray's name alone, to change there)
        attrs["units"] = attrs.pop("data_units")
    coords = {}
    for name, coord in patch.coords.items():
        if coord._raw.is_blank:
            continue
        on = patch.coords.dim_map[name]
        if not on and coord._raw.size != 1:
            continue
        values = coord.values
        if coord._raw.is_text:
            values = np.array(values.to_pylist(), dtype=str)
        if not on:
            values = values.reshape(())
        # (a time's units are its dtype's)
        timed = values.dtype.kind in "mM"
        units = {} if coord.units is None or timed else {"units": coord.units}
        coords[name] = (on, values, units)
    return coords, attrs


def of_labelled(cls, data, dims, coords: dict, attrs: dict):
    """The patch of samples with what `labelled()` gives. Text that labels
    the whole patch becomes an attr."""
    attrs = dict(attrs)
    units = attrs.pop("units", None)
    if units is not None:
        attrs["data_units"] = units
    named = {}
    for name, (on, values, own) in coords.items():
        if not on and isinstance(np.asarray(values).item(), str):
            attrs[name] = np.asarray(values).item()
            continue
        named[name] = (on, get_coord(values, units=own.get("units")))
    return cls(data, named, dims, attrs)


def to_xarray(patch):
    xr = import_xarray()
    coords, attrs = labelled(patch)
    return xr.DataArray(patch.data, coords=coords, dims=patch.dims, attrs=attrs)


def from_xarray(cls, array):
    coords = {n: (c.dims, c.values, c.attrs) for n, c in array.coords.items()}
    return of_labelled(cls, _kept(array.values), array.dims, coords, array.attrs)


def channels(patch, what: str):
    """The codes of each channel of a patch by ObsPy's names, and the evenly
    sampled time; `rows()` gives the samples of each. ``what`` asks, in
    errors."""
    others = tuple(dim for dim in patch.dims if dim != "time")
    if "time" not in patch.dims or len(others) > 1:
        raise ValueError(
            f"{what}: the patch has dimensions {patch.dims}, not time and at most "
            "one other"
        )
    if patch.dtype.kind == "c":
        raise ValueError(f"{what}: the samples are complex")
    time = patch.get_coord("time")
    if time.step_exact is None and len(time) < 2:
        raise ValueError(
            f"{what}: {len(time)} samples along time give no sampling rate"
        )
    if len(time) and time.dtype.kind != "M":
        raise ValueError(f"{what}: the times of the patch are numbers, not dates")
    if time.step_exact is None:
        raise ValueError(f"{what}: the time of the patch is not evenly sampled")
    if time.step_exact <= 0:
        raise ValueError(f"{what}: the times of the patch decrease")
    return _bindings.read_codes(patch._raw), time


def rows(patch) -> np.ndarray:
    """The samples of a patch, one row for each of its `channels()`."""
    return np.atleast_2d(patch.transpose(..., "time").data)


def start(time) -> int:
    """The first of these times, which do not decrease (ns since 1970)."""
    return int(time.min().astype("i8"))


def to_obspy(patch):
    obspy = import_obspy()
    header, time = channels(patch, "to_obspy")
    coded = any(any(codes) for codes in header.values())
    header["sampling_rate"] = float(1 / time.step_exact)
    if len(time):
        header["starttime"] = obspy.UTCDateTime(ns=start(time))
    for dim in patch.dims:  # what tells the traces apart where no code does
        coord = patch.coords[dim]
        if dim == "time" or dim in header or coord._raw.is_blank:
            continue
        if dim == "seed_id" and coded:
            continue
        labels = coord.values
        if dim == "distance":
            metres = _bindings.scale(coord.units, "m")
            if metres is None:
                raise ValueError(f"to_obspy: distance is in {coord.units}, no length")
            labels = labels * metres
        header[dim] = labels.tolist()
    on = patch.coords.dim_map
    others = tuple(dim for dim in patch.dims if dim != "time")
    names = [name for name in WINDOW if on.get(name) == others]
    if "reference_time" in names and _are_times(patch.coords["reference_time"]):
        times, *labels = (patch.coords[name].values.tolist() for name in names)
        times = [obspy.UTCDateTime(ns=ns) for ns in times]
        windows = zip(times, *labels, strict=True)
        header["window"] = [dict(zip(names, w, strict=True)) for w in windows]
    traces = []
    for k, row in enumerate(rows(patch)):
        own = {n: v[k] if isinstance(v, list) else v for n, v in header.items()}
        traces.append(obspy.Trace(data=np.array(row), header=own))
    return obspy.Stream(traces)


def time_grid(start: int, rate: float, count: int) -> Coord:
    """The times of ``count`` samples at ``rate`` (Hz) from ``start`` (ns since
    1970) on, rounded as ObsPy's are."""
    step = 10**9 / Fraction(*_bindings.simplest_fraction(rate))
    # (the engine keeps count * denominator in 64 bits, and a spool the
    # numerator; what this leaves out of a long trace of an odd rate is about
    # a nanosecond at its end)
    most = min(2**61 // max(count, 1), int(2**61 / step))
    step = step.limit_denominator(max(most, 1))
    # Half a nanosecond past the start: rounded, as ObsPy's times are, where
    # a grid's labels are rounded down. (An exact half goes up; ObsPy rounds
    # it to even.)
    num, den = 2 * step.numerator, 2 * step.denominator
    return _of_grid((start, num, den, count, step.denominator), "<M8[ns]", None)


def _are_times(coord: Coord) -> bool:
    """Whether every label is a time."""
    return coord.dtype.kind == "M" and not np.isnat(coord.values).any()


def patches_of(cls, stream, skipped: list[str]) -> list:
    """A patch for each trace of a stream (or a trace), or for each stretch
    between the gaps (masked samples) of one, at the times of the trace. The
    ids of log channels go to ``skipped``."""
    obspy = import_obspy()
    patches = []
    for trace in [stream] if isinstance(stream, obspy.Trace) else stream:
        if trace.data.dtype.kind in "SU" or trace.stats.sampling_rate == 0:
            skipped.append(trace.id)
            continue
        samples, gappy = trace.data, np.ma.isMaskedArray(trace.data)
        if gappy:
            stats, trace = trace.stats, obspy.Trace(samples.data)
            trace.stats = stats  # (a copy can round the rate in its last digit)
        try:
            patch = cls.from_obspy(trace)
        except ValueError as e:
            why = str(e).removeprefix("from_obspy: ")
            raise ValueError(f"from_obspy: {trace.id}: {why}") from None
        if not gappy:
            patches.append(patch)
            continue
        for part in np.ma.flatnotmasked_contiguous(samples):
            patches.append(patch.select(time=(part.start, part.stop), samples=True))
    return patches


def warn_skipped(skipped: list[str]) -> None:
    """One warning for what `patches_of()` left out."""
    if skipped:
        from seis.core import _warn  # (it imports pandas)

        _warn.warn_events(
            MissingWaveformWarning,
            "left out: text, or a sampling rate of 0 Hz, as log channels have",
            skipped,
            noun="channel(s)",
        )


def from_obspy(cls, obj):
    obspy = import_obspy()
    traces = [obj] if isinstance(obj, obspy.Trace) else list(obj)
    if not traces:
        raise ValueError("from_obspy: the stream is empty")
    if any(np.ma.isMaskedArray(trace.data) for trace in traces):
        raise ValueError(
            "from_obspy: a trace has gaps (masked samples); seis.Spool.from_obspy() "
            "makes a patch of each part between them"
        )
    first = traces[0].stats
    shared = _shared(traces[0])
    for trace in traces[1:]:
        for name, value in _shared(trace).items():
            if value != shared[name]:
                raise ValueError(
                    f"from_obspy: the traces differ in {name}; make one patch for "
                    "each with seis.Spool.from_obspy()"
                )
    if len(traces) == 1:
        data = _kept(traces[0].data)[np.newaxis]
    else:
        data = _stacked([trace.data for trace in traces])
    if data.dtype == bool:  # (of no patch: a trigger's 0 and 1)
        data = data.astype(np.uint8)
    if not 0 < first.sampling_rate < np.inf:
        raise ValueError(f"from_obspy: a sampling rate of {first.sampling_rate} Hz")
    coords = recorded([[trace.stats[c] for c in CODES] for trace in traces])
    windows = [_window(trace.stats) for trace in traces]
    for name in windows[0]:
        labels = np.array([window[name] for window in windows])
        labels = get_coord(labels, units="s" if name == "offset" else None)
        coords[name] = ("seed_id", labels)
    time = time_grid(first.starttime.ns, first.sampling_rate, data.shape[1])
    return cls(data, coords | {"time": time}, ("seed_id", "time"))


def _shared(trace) -> dict:
    """What the traces of one patch have in common. (ObsPy's times compare
    equal within a microsecond, so the start is in nanoseconds; and a trace
    made with the header of another keeps the ``npts`` of that one.)"""
    return {
        "starttime": trace.stats.starttime.ns,
        "sampling_rate": trace.stats.sampling_rate,
        "npts": len(trace.data),
        "dtype": trace.data.dtype,
        "window": list(_window(trace.stats)),
    }


def _window(stats) -> dict:
    """The labels of a window `to_obspy()` (or the user) put in
    ``stats.window``; of another trace none."""
    window = stats.get("window")
    if not isinstance(window, Mapping) or "reference_time" not in window:
        return {}
    ns = import_obspy().UTCDateTime(window["reference_time"]).ns
    labels = {n: window[n] for n in WINDOW if window.get(n) is not None}
    return labels | {"reference_time": np.datetime64(ns, "ns")}


def recorded(ids: list) -> dict:
    """The coordinates along the channels that the miniSEED reader gives a
    ``(seed_id, time)`` patch of channels of these codes (`CODES`)."""
    coords = {"seed_id": _bindings.seed_ids(ids)}
    coords |= zip(CODES, map(list, zip(*ids, strict=True)), strict=True)
    if sources := _bindings.source_ids(ids):
        coords["source_id"] = sources
    return {name: ("seed_id", labels) for name, labels in coords.items()}


def from_timeseries(cls, data, start, step, units, channel, distance, coords):
    several = isinstance(data, list | tuple) and len(data) and np.ndim(data[0])
    data = _stacked(data) if several else np.asanyarray(data)
    if data.ndim not in (1, 2):
        raise ValueError(
            f"data: {data.ndim} dimensions, not time alone or channels and time; "
            "give their coordinates to seis.Patch(...)"
        )
    data = data[np.newaxis] if data.ndim == 1 else data
    rows, count = data.shape
    time = get_coord(start=_seconds_read(start), step=step, shape=count)
    if getattr(time.dtype, "kind", "") != "M":
        raise ValueError(f"start: {start!r} is not a time")
    if not (time.step_exact or 0) > 0:
        raise ValueError(f"step: {step!r} is not above 0")
    along = dict(coords or {})
    if "time" in along:
        raise ValueError("coords: the times are those of `start` and `step`")
    if taken := sorted(along.keys() & {"channel", "distance"}):
        raise ValueError(f"coords: {taken[0]} is an argument of its own")
    along = {"distance": distance, **along}
    along = {name: labels for name, labels in along.items() if labels is not None}
    attrs = {} if units is None else {"data_units": str(units)}
    # (each channel has a distance, which then tells the channels apart)
    apart = channel is None and distance is not None and np.ndim(distance) > 0
    on = "distance" if apart else "channel"
    made = {name: _along(name, labels, rows) for name, labels in along.items()}
    named = {}
    if on == "channel":
        channel = np.arange(rows) if channel is None else np.atleast_1d(channel)
        channel = _along("channel", channel, rows)
        if ids := _ids(channel):
            on, named = "seed_id", recorded(ids)
            if twice := sorted(named.keys() & along.keys()):
                raise ValueError(f"{twice[0]}: the ids in `channel` state it already")
        else:
            made["channel"] = channel
    made = {name: (on, labels) for name, labels in made.items()} | named
    return cls(data, made | {"time": time}, (on, "time"), attrs)


def _seconds_read(time):
    """A number of seconds since 1970 as the time `select` reads it as: that of
    the decimal it is written as. Anything else, or none in range, as it is."""
    number = np.asarray(time)
    if number.ndim or number.dtype.kind not in "iuf":
        return time
    seconds = number.item()
    if not abs(seconds) < 2**63 / 1e9:  # (nor is NaN)
        return time
    return np.datetime64(round(Fraction(str(seconds)) * 10**9), "ns")


def _along(name: str, labels, rows: int) -> Coord:
    """The coordinate of the rows that an argument gives: a label for each or
    one for all, distances in metres where they state no units."""
    if hasattr(labels, "as_py"):  # (one label of Arrow's, as of a patch)
        labels = labels.as_py()
    coord = get_coord([labels] * rows if np.ndim(labels) == 0 else labels)
    if coord.shape != (rows,):
        raise ValueError(
            f"{name}: labels of shape {coord.shape} for {rows} rows of samples; a row "
            "is a channel, and time runs along it"
        )
    if name != "distance" or coord.units is not None:
        return coord
    if (grid := coord._raw.grid) is not None:  # (its step stays exact)
        return _of_grid(grid, coord.dtype.str, "m")
    return get_coord(coord.values, units="m")


def _ids(channel: Coord) -> list[list[str]]:
    """The codes of the channels' labels, none unless all are full ids."""
    if not channel._raw.is_text:
        return []
    ids = [label.split(".") for label in channel.values.to_pylist()]
    if not all(len(codes) > 3 for codes in ids):
        return []

    # (a label has the dots of its codes as %2E, but those of the location)
    def code(part: str) -> str:
        return part.replace("%2E", ".").replace("%25", "%")

    return [
        [code(net), code(sta), ".".join(loc), code(cha)] for net, sta, *loc, cha in ids
    ]
