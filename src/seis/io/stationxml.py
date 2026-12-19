"""
FDSN StationXML: `write_stationxml()`; inventories are read by
``seis.read_inventory`` (a Rust reader into a lazy ObsPy-compatible
inventory, ObsPy for everything else).

`seis.io.read_stations()` reads StationXML into a channel table
(`seis.core.stations.channel_table()`); ObsPy's other inventory formats
(``SC3ML``, ``STATIONTXT``, ``RESP``, ...) are read when named with
``format=``.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import pandas as pd

from seis.core._keys import is_inventory
from seis.core.stations import channel_table
from seis.io._format import Format
from seis.io._source import Source, write_bytes

if TYPE_CHECKING:
    from obspy import Inventory, UTCDateTime

__all__ = ["write_stationxml"]


def _inventory_of(stations) -> Inventory:
    """
    ``stations`` as an ObsPy Inventory: an Inventory as it is; a station or
    channel table (`seis.core.stations.channel_table()`) as networks
    of stations of channels with the table's coordinates and epochs (a row
    with an empty channel code is a station without channels, one station
    per epoch; a station's coordinates are its first row's).
    """
    if is_inventory(stations):
        return stations
    from obspy import Inventory
    from obspy.core.inventory import Channel, Network, Station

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
                    start_date=_date(r["start_date"]),
                    end_date=_date(r["end_date"]),
                )
                for r in ch.to_dict("records")
                if r["channel"]
            ]
            if channels:
                out.append(
                    Station(
                        sta,
                        latitude=first.latitude,
                        longitude=first.longitude,
                        elevation=first.elevation,
                        channels=channels,
                    )
                )
                continue
            # a station without channels: one per epoch
            out += [
                Station(
                    sta,
                    latitude=r["latitude"],
                    longitude=r["longitude"],
                    elevation=r["elevation"],
                    start_date=_date(r["start_date"]),
                    end_date=_date(r["end_date"]),
                )
                for r in ch.to_dict("records")
            ]
        networks.append(Network(net, stations=out))
    return Inventory(networks=networks, source="seis")


def _date(value) -> UTCDateTime | None:
    """An epoch bound of a channel table as ObsPy takes it (None: open)."""
    from obspy import UTCDateTime

    return None if pd.isna(value) else UTCDateTime(pd.Timestamp(value).isoformat())


def _write_inventory(stations, path, format: str, **options) -> None:
    """Write ``stations`` (an Inventory or a station table) with ObsPy's
    ``format`` writer to ``path`` (atomically) or a binary file object."""
    from seis.io._obspy import obspy_bytes

    inventory = _inventory_of(stations)
    write_bytes(path, obspy_bytes(inventory, format, "stations", options))


def write_stationxml(stations, path) -> None:
    """
    Write stations as FDSN StationXML.

    A table gives networks, stations and channels with coordinates only.

    Parameters
    ----------
    stations : Inventory or DataFrame
        An ObsPy or seis Inventory, or a station or channel table.
    path : str, os.PathLike or file object
        A path, written atomically and compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix, or a binary file object.
    """
    _write_inventory(stations, path, "STATIONXML")


def _read_stations(src: Source, format: str | None = None, **options) -> pd.DataFrame:
    """The channel table of an inventory file read by
    `seis.read_inventory()` (``format`` None: StationXML or detected by
    ObsPy)."""
    from seis.inventory import read_inventory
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
