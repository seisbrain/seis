"""
FDSN StationXML: `write_stationxml()` (a Rust writer, ObsPy's for
inventories made of ObsPy objects); inventories are read by
``seis.read_inventory`` (a Rust reader into a lazy ObsPy-compatible
inventory, ObsPy for everything else).

`seis.io.read_stations()` reads StationXML into a channel table
(`seis.core.stations.channel_table()`); ObsPy's other inventory formats
(``SC3ML``, ``STATIONTXT``, ``RESP``, ...) are read when named with
``format=``.
"""

from __future__ import annotations

import io
import time
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from obspy import Inventory

from seis._seis import stationxml as _sx
from seis.core.stations import channel_table
from seis.inventory import read_inventory
from seis.io._format import Format
from seis.io._source import Source, write_bytes

__all__ = ["write_stationxml"]


#: The least and the largest value of a channel table's coordinates
#: (degrees, m) in StationXML.
_BOUNDS = {
    "latitude": (-90.0, 90.0),
    "longitude": (-180.0, 180.0),
    "elevation": (-np.finfo(float).max, np.finfo(float).max),
    "depth": (-np.finfo(float).max, np.finfo(float).max),
}


def _document(stations) -> bytes:
    """
    The StationXML file of a station or channel table
    (`seis.core.stations.channel_table()`): networks of stations of channels
    with the table's coordinates and epochs (a row with an empty channel code
    is a station without channels, one station per epoch; a station's
    coordinates are its first row's).
    """
    import seis

    table = channel_table(stations)
    codes = ["network", "station", "location", "channel"]
    table = table.assign(**{c: table[c].str.strip() for c in codes})
    channels = table["channel"] != ""
    stations = [table["network"], table["station"]]
    with_channels = channels.groupby(stations).transform("any")
    for name, (low, high) in _BOUNDS.items():
        # (Only the values that are written.)
        used = channels
        if name != "depth":
            used = used | ~with_channels | ~table.duplicated(codes[:2])
        values = table[name]
        bad = np.flatnonzero(used & ~values.between(low, high))
        if len(bad):
            row = table.iloc[bad[0]]
            raise ValueError(
                f"stations: the {name} of {row['network']}.{row['station']} is not "
                f"between {low:g} and {high:g}: {row[name]}"
            )
    networks: dict[str, dict[str, list]] = {}
    rows: Iterable[Any] = table.itertuples(index=False)
    for row in rows:
        networks.setdefault(row.network, {}).setdefault(row.station, []).append(row)
    return _sx.write_new(
        [(net, _stations(stations)) for net, stations in networks.items()],
        source="seis",
        module=f"seis {seis.__version__}",
        module_uri="https://seisbrain.github.io/seis",
        created=time.time_ns() // 1000 * 1000,
    )


def _stations(rows: dict[str, list]) -> list[tuple]:
    """The stations of a network, by code its rows of a channel table, as
    `seis._seis.stationxml.write_new` takes them."""
    out = []
    for code, epochs in rows.items():
        channels = [
            (
                r.channel,
                r.location,
                (r.latitude, r.longitude, r.elevation, r.depth),
                _epoch(r),
            )
            for r in epochs
            if r.channel
        ]
        # a station without channels: one per epoch
        for r in epochs[:1] if channels else epochs:
            position = (r.latitude, r.longitude, r.elevation)
            epoch = (None, None) if channels else _epoch(r)
            out.append((code, position, epoch, channels))
    return out


def _epoch(row) -> tuple[int | None, int | None]:
    """The epoch of a row of a channel table (ns since 1970, None: open)."""
    start, end = row.start_date, row.end_date
    return (
        None if pd.isna(start) else start.value,
        None if pd.isna(end) else end.value,
    )


def _write_inventory(stations, path, format: str, **options) -> None:
    """Write ``stations`` (an Inventory or a station table) with ObsPy's
    ``format`` writer to ``path`` (atomically) or a binary file object."""
    from seis.io._obspy import obspy_bytes

    if not isinstance(stations, Inventory):
        stations = read_inventory(_document(stations))
    write_bytes(path, obspy_bytes(stations, format, "stations", options))


def write_stationxml(stations, path) -> None:
    """
    Write stations as FDSN StationXML.

    A table gives networks, stations and channels with coordinates only. An
    inventory `seis.read_inventory()` read from StationXML, or a selection of
    it, is written with everything the file has for it, as the file has it
    (see `seis.Inventory.write()`); any other inventory is written by ObsPy.

    Parameters
    ----------
    stations : Inventory or DataFrame
        An ObsPy or seis Inventory, or a station or channel table.
    path : str, os.PathLike or file object
        A path, written atomically and compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix, or a binary file object.

    Raises
    ------
    ValueError
        For a table with coordinates StationXML does not allow (a latitude
        outside -90 to 90 or a longitude outside -180 to 180 degrees, a value
        that is not finite).
    """
    if isinstance(stations, Inventory):
        _write_inventory(stations, path, "STATIONXML")
    else:
        write_bytes(path, _document(stations))


def _read_stations(src: Source, format: str | None = None, **options) -> pd.DataFrame:
    """The channel table of an inventory file read by
    `seis.read_inventory()` (``format`` None: StationXML or detected by
    ObsPy)."""
    from seis.io._obspy import on_disk

    try:
        if format is None or format.upper() == "STATIONXML":
            # (seis's Rust reader, from memory)
            inventory = read_inventory(io.BytesIO(src.data()), format, **options)
        else:
            with on_disk(src) as path:
                inventory = read_inventory(path, format, **options)
    except TypeError:
        raise
    except Exception as e:  # (ObsPy's readers raise many kinds)
        what = format or "an inventory"
        raise ValueError(f"{src.name}: not readable as {what}: {e}") from e
    return channel_table(inventory)


def _read(src: Source, kind: str) -> pd.DataFrame:
    return _read_stations(src, "STATIONXML")


def _write(data, dest, kind: str) -> None:
    write_stationxml(data, dest)


def _sniff(src: Source, kind: str | None) -> bool:
    from seis.io._obspy import xml_root

    return xml_root(src) == "fdsnstationxml"


_FORMATS = (
    Format(
        name="stationxml",
        module="seis.io.stationxml",
        description="FDSN StationXML 1.0-1.2 inventories",
        reads=("stations",),
        writes=("stations",),
        read=_read,
        write=_write,
        sniff=_sniff,
        extensions=(".xml",),
    ),
)
