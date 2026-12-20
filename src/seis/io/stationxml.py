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
import warnings
from collections.abc import Iterable
from typing import Any

import pandas as pd

from seis._seis import stationxml as _sx
from seis.core._keys import is_inventory
from seis.core.stations import channel_table
from seis.core.times import ExactTime, text_ns
from seis.io._format import Format
from seis.io._source import Source, write_bytes

__all__ = ["write_stationxml"]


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
    networks: dict[str, dict[str, list]] = {}
    rows: Iterable[Any] = table.itertuples(index=False)
    for row in rows:
        networks.setdefault(row.network, {}).setdefault(row.station, []).append(row)
    try:
        return _sx.write_new(
            [(net, _stations(rows)) for net, rows in networks.items()],
            source="seis",
            module=f"seis {seis.__version__}",
            module_uri="https://seisbrain.github.io/seis",
            created=time.time_ns() // 1000 * 1000,
        )
    except ValueError as e:
        raise ValueError(f"stations: {e}") from None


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
    from seis.inventory import read_inventory
    from seis.io._obspy import obspy_bytes

    if not is_inventory(stations):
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
    if is_inventory(stations):
        _write_inventory(stations, path, "STATIONXML")
    else:
        write_bytes(path, _document(stations))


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


def warn_dropped(doc, stacklevel: int) -> None:
    """Warn, as ObsPy does, of the channels of a document that are not read."""
    for loc, code, sta in doc.dropped():
        warnings.warn(
            f"Channel {loc}.{code} of station {sta} does not have a complete set "
            "of coordinates (latitude, longitude), elevation and depth and thus "
            "it cannot be read. It will not be part of the final inventory object.",
            UserWarning,
            stacklevel=stacklevel + 1,
        )


def document_table(doc, kept: tuple | None = None) -> pd.DataFrame:
    """The channel table of a document (`seis._seis.stationxml.parse`, its
    times resolved), or of its networks, stations and channels ``kept``
    (indices): that of the inventory ObsPy reads from it (dates the table
    does not hold are not checked)."""
    columns = doc.columns()

    def frame(kind: str, *names: str) -> pd.DataFrame:
        cols = columns[kind]
        out = pd.DataFrame({name: cols[name] for name in names})
        for name in ("start", "end"):
            times = [None if t is None else ExactTime(t) for t in cols[name]]
            out[f"{name}_date"] = pd.Series(times, dtype=object)
        return out

    position = ("latitude", "longitude", "elevation")
    stations = frame("stations", "network", "code", *position)
    channels = frame("channels", "station", "location", "code", *position, "depth")
    channels = channels.rename(columns={"code": "channel"})
    written = stations
    if kept is not None:
        channels, written = channels.iloc[kept[2]], stations.iloc[kept[1]]
    alone = written[~written.index.isin(channels["station"])]
    rows = pd.concat([channels, alone.rename_axis("station").reset_index()])
    rows = rows.sort_values("station", kind="stable", ignore_index=True)
    of = stations.iloc[rows["station"]].reset_index(drop=True)
    codes = columns["networks"]["code"].to_numpy(zero_copy_only=False)
    return channel_table(rows.assign(network=codes[of["network"]], station=of["code"]))


def _read(src: Source, kind: str) -> pd.DataFrame:
    from seis.io._obspy import MISSING, installed

    data = src.data()
    try:
        doc = _sx.parse(data)
    except ValueError as e:
        if not installed():
            raise ValueError(f"{src.name}: {e}{MISSING}") from None
        return _read_stations(src, "STATIONXML")  # (read, or refused, by ObsPy)
    warn_dropped(doc, 4)  # (at the caller of `seis.io.read_stations`)
    doc.resolve_times([text_ns(t) for t in doc.time_texts()])
    return document_table(doc)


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
