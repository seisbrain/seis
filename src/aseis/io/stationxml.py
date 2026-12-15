"""
FDSN StationXML: `read_inventory()` (``aseis.read_inventory``, Rust
reader into a lazy ObsPy-compatible inventory, ObsPy for everything else)
and `write_stationxml()`.

`aseis.io.read_stations()` reads StationXML into a channel table
(`aseis.core.stations.channel_table()`); ObsPy's other inventory formats
(``SC3ML``, ``STATIONTXT``, ``RESP``, ...) are read when named with
``format=``.
"""

from __future__ import annotations

import io

import pandas as pd
from obspy import Inventory
from obspy.core.inventory import Channel, Network, Station

from aseis.core.stations import channel_table
from aseis.inventory import read_inventory
from aseis.io._format import Format
from aseis.io._source import Source, write_bytes

__all__ = ["read_inventory", "write_stationxml"]


def inventory_of(stations) -> Inventory:
    """
    ``stations`` as an ObsPy Inventory: an Inventory as it is; a station or
    channel table (`aseis.core.stations.channel_table()`) as networks
    of stations of channels with the table's coordinates (a row with an
    empty channel code is a station without channels; a station's
    coordinates are its first row's).
    """
    if isinstance(stations, Inventory):
        return stations
    table = channel_table(stations)
    networks = []
    for net, rows in table.groupby("network", sort=False):
        out = []
        for sta, ch in rows.groupby("station", sort=False):
            first = ch.iloc[0]
            channels = [
                Channel(
                    r["channel"],
                    r["location"],
                    latitude=r["latitude"],
                    longitude=r["longitude"],
                    elevation=r["elevation"],
                    depth=r["depth"],
                )
                for r in ch.to_dict("records")
                if r["channel"]
            ]
            out.append(
                Station(
                    sta,
                    latitude=first.latitude,
                    longitude=first.longitude,
                    elevation=first.elevation,
                    channels=channels,
                )
            )
        networks.append(Network(net, stations=out))
    return Inventory(networks=networks, source="aseis")


def write_inventory(stations, path, format: str, **options) -> None:
    """Write ``stations`` (an Inventory or a station table) with ObsPy's
    ``format`` writer to ``path`` (atomically) or a binary file object."""
    from aseis.io._obspy import obspy_bytes

    inventory = inventory_of(stations)
    write_bytes(path, obspy_bytes(inventory, format, "stations", options))


def write_stationxml(stations, path) -> None:
    """
    Write stations as FDSN StationXML.

    A table gives networks, stations and channels with coordinates only.

    Parameters
    ----------
    stations : Inventory or DataFrame
        An ObsPy or aseis Inventory, or a station or channel table.
    path : str, os.PathLike or file object
        A path, written atomically and compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix, or a binary file object.
    """
    write_inventory(stations, path, "STATIONXML")


def read_stations(src: Source, format: str | None = None, **options) -> pd.DataFrame:
    """The channel table of an inventory file read by
    `read_inventory()` (``format`` None: StationXML or detected by
    ObsPy)."""
    from aseis.io._obspy import on_disk

    try:
        if format is None or format.upper() == "STATIONXML":
            # (aseis's Rust reader, from memory)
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
    return read_stations(src, "STATIONXML")


def _write(data, dest, kind: str) -> None:
    write_stationxml(data, dest)


def _sniff(src: Source, kind: str | None) -> bool:
    from aseis.io._obspy import xml_root

    return xml_root(src) == "fdsnstationxml"


FORMATS = (
    Format(
        name="stationxml",
        module="aseis.io.stationxml",
        description="FDSN StationXML 1.0-1.2 inventories",
        reads=("stations",),
        writes=("stations",),
        read=_read,
        write=_write,
        sniff=_sniff,
        extensions=(".xml",),
    ),
)
