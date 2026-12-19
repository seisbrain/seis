"""Patches from and to DASCore, xarray and ObsPy. DASCore and ObsPy are
imported only here, where a conversion asks for them."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from seis._patch._coords import Coord, get_coord
from seis._seis import patch as _bindings

#: ObsPy's name of each code and the coordinate that holds it, as the
#: readers of miniSEED and SAC name them.
_CODES = {
    "network": "network",
    "station": "station",
    "location": "location",
    "channel": "seed_channel",
}


def import_dascore():
    try:
        import dascore
    except ImportError as e:
        raise ImportError(
            "this conversion needs DASCore: pip install 'dascore>=1.0.0b1'"
        ) from e
    return dascore


def import_obspy():
    try:
        import obspy
    except ImportError as e:
        raise ImportError("this conversion needs ObsPy: pip install obspy") from e
    return obspy


def _kept(data) -> np.ndarray:
    """Samples another library holds: as they are if they are read-only,
    else a copy, since its objects are changed in place."""
    data = np.asanyarray(data)
    if isinstance(data, np.ma.MaskedArray):
        raise ValueError("data: masked samples are not supported; fill them first")
    return data.copy() if data.flags.writeable else data


def to_dascore(patch):
    dascore = import_dascore()
    coords = {
        name: (patch.coords.dim_map[name], dascore.get_coord(**coord._request()))
        for name, coord in patch.coords.items()
    }
    return dascore.Patch(
        data=patch.data, coords=coords, dims=patch.dims, attrs=dict(patch.attrs)
    )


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
    values = coord.values
    time = values.dtype.kind in "mM"
    units = None if time else units
    if time and coord.evenly_sampled and len(values):
        out = get_coord(
            start=values[0], step=coord.step_exact, shape=coord.shape, units=units
        )
        if np.array_equal(out.values, values):
            return out
    return get_coord(values, units=units)


def to_xarray(patch):
    import xarray as xr

    attrs = {k: v for k, v in patch.attrs.items() if v is not None}
    if "data_units" in attrs:
        attrs["units"] = attrs["data_units"]
    coords = {}
    for name, coord in patch.coords.items():
        if coord._raw.is_blank:
            continue
        values = coord.values
        if coord._raw.is_text:
            values = np.array(values.to_pylist(), dtype=str)
        # (a time's units are its dtype's)
        timed = values.dtype.kind in "mM"
        units = {} if coord.units is None or timed else {"units": coord.units}
        coords[name] = (patch.coords.dim_map[name], values, units)
    return xr.DataArray(patch.data, coords=coords, dims=patch.dims, attrs=attrs)


def from_xarray(cls, array):
    attrs = dict(array.attrs)
    units = attrs.pop("units", None)
    if units is not None:
        attrs.setdefault("data_units", units)
    coords = {}
    for name, coord in array.coords.items():
        labels = get_coord(coord.values, units=coord.attrs.get("units"))
        coords[name] = (coord.dims, labels)
    return cls(_kept(array.values), coords, array.dims, attrs)


def to_obspy(patch):
    obspy = import_obspy()
    others = [dim for dim in patch.dims if dim != "time"]
    if "time" not in patch.dims or len(others) > 1:
        raise ValueError(
            f"to_obspy: the patch has dimensions {patch.dims}; a stream has time and "
            "at most one other"
        )
    time = patch.get_coord("time")
    if time.step_exact is None or (len(time) and time.dtype.kind != "M"):
        raise ValueError("to_obspy: the time of the patch is not evenly sampled")
    header = {"sampling_rate": float(1 / time.step_exact)}
    if len(time):
        header["starttime"] = obspy.UTCDateTime(ns=int(time.values[0].astype("i8")))
    rows = np.atleast_2d(patch.transpose(..., "time").data)
    along = patch.coords.dim_map
    for code, name in _CODES.items():
        if along.get(name) == tuple(others) and patch.coords[name]._raw.is_text:
            header[code] = patch.get_array(name).to_pylist()
        else:
            # (a one-dimensional patch may call its channel either)
            held = patch.attrs.get(name) or patch.attrs.get(code) or ""
            header[code] = [str(held)] * len(rows)
    for dim in others:  # what tells the traces apart where no code does
        if dim not in header and not patch.coords[dim]._raw.is_blank:
            header[dim] = patch.get_array(dim).tolist()
    traces = []
    for k, row in enumerate(rows):
        own = {n: v[k] if isinstance(v, list) else v for n, v in header.items()}
        traces.append(obspy.Trace(data=np.array(row), header=own))
    return obspy.Stream(traces)


def from_obspy(cls, obj):
    obspy = import_obspy()
    traces = [obj] if isinstance(obj, obspy.Trace) else list(obj)
    if not traces:
        raise ValueError("from_obspy: the stream is empty")
    first = traces[0].stats
    for trace in traces[1:]:
        for name in ("starttime", "sampling_rate", "npts"):
            if trace.stats[name] != first[name]:
                raise ValueError(
                    f"from_obspy: the traces differ in {name}; make one patch for "
                    "each with seis.Spool.from_obspy()"
                )
    if len(traces) == 1:
        data = _kept(traces[0].data)[np.newaxis]
    else:
        data = np.stack([np.ma.getdata(_kept(trace.data)) for trace in traces])
    step = Fraction(*_bindings.Coord.step_from_rate(first.sampling_rate))
    start = np.datetime64(first.starttime.ns, "ns")
    coords = {
        "channel": np.arange(len(traces)),
        "time": get_coord(start=start, step=step, shape=first.npts),
        "source_id": ("channel", [_source_id(trace.stats) for trace in traces]),
    }
    for code, name in _CODES.items():
        coords[name] = ("channel", [trace.stats[code] for trace in traces])
    # as the miniSEED reader tags a patch
    tag = ".".join((first.network, first.location, first.channel))
    return cls(data, coords, ("channel", "time"), {"tag": tag})


def _source_id(stats) -> str:
    """The FDSN source identifier of a trace's codes."""
    channel = stats.channel
    if len(channel) == 3:  # band, source and subsource
        channel = "_".join(channel)
    elif not channel:
        channel = "__"
    return f"FDSN:{stats.network}_{stats.station}_{stats.location}_{channel}"
