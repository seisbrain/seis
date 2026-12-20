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
from seis.core.stations import _channel_rows, channel_table
from seis.core.times import ExactTime, text_ns
from seis.io._format import Format
from seis.io._source import Source, text_arrays, write_bytes

__all__ = ["write_stationxml"]


def _document(stations) -> bytes:
    """
    The StationXML file of a station or channel table
    (`seis.core.stations.channel_table()`): networks of stations of channels
    with the table's coordinates and epochs, and its sites, azimuths, dips and
    sampling rates if it has them (a row with an empty channel code is a
    station without channels, one station per epoch; a station's coordinates
    and site are its first row's).
    """
    import seis

    table = _channel_rows(stations)
    codes = ["network", "station", "location", "channel"]
    table = table.assign(**{c: table[c].str.strip() for c in codes})
    more = stations.reindex(columns=[*_CHANNEL_VALUES, "site"]).iloc[table.index]
    for name in _CHANNEL_VALUES:
        table[name] = pd.to_numeric(more[name]).array
    table["site"] = more["site"].astype(object).where(more["site"].notna(), "").array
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


#: The columns beside those of a channel table that `_document()` writes.
_CHANNEL_VALUES = ("azimuth", "dip", "sampling_rate")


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
                tuple(float(getattr(r, name)) for name in _CHANNEL_VALUES),
            )
            for r in epochs
            if r.channel
        ]
        # a station without channels: one per epoch
        for r in epochs[:1] if channels else epochs:
            position = (r.latitude, r.longitude, r.elevation)
            epoch = (None, None) if channels else _epoch(r)
            out.append((code, position, epoch, str(r.site), channels))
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
    from seis.inventory import _model, read_inventory
    from seis.io._obspy import obspy_bytes

    if isinstance(stations, _model.Inventory):
        stations = stations.to_obspy()
    elif not is_inventory(stations):
        stations = read_inventory(_document(stations))
    write_bytes(path, obspy_bytes(stations, format, "stations", options))


def write_stationxml(stations, path) -> None:
    """
    Write stations as FDSN StationXML.

    A table gives networks, stations and channels with coordinates, epochs and
    what its columns ``azimuth`` and ``dip`` (degrees), ``sampling_rate`` (Hz)
    and ``site`` hold, if it has them. An inventory `seis.read_inventory()`
    read from StationXML, or a selection of it, is written with everything the
    file has for it, as the file has it (see `seis.Inventory.write()`); any
    other inventory is written by ObsPy.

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
        For a table with values StationXML does not allow (a latitude or dip
        outside -90 to 90 degrees, a longitude outside -180 to 180, an azimuth
        outside 0 to 360, a coordinate that is not finite).
    """
    from seis.inventory import _model

    if isinstance(stations, _model.Inventory):
        stations.write(path)
    elif is_inventory(stations):
        _write_inventory(stations, path, "STATIONXML")
    else:
        write_bytes(path, _document(stations))


def _read_inventory(src: Source, format: str | None = None, **options):
    """The inventory of a file read by `seis.read_inventory()` (``format``
    None: StationXML or detected by ObsPy)."""
    from seis.inventory import read_inventory
    from seis.io._obspy import on_disk

    try:
        if format is None or format.upper() == "STATIONXML":
            # (seis's Rust reader, from memory)
            return read_inventory(io.BytesIO(src.data()), format, **options)
        with on_disk(src) as path:
            return read_inventory(path, format, **options)
    except Exception as e:  # (ObsPy's readers raise many kinds)
        if options and isinstance(e, TypeError):
            raise  # (a keyword the reader does not take)
        what = format or "an inventory"
        raise ValueError(f"{src.name}: not readable as {what}: {e}") from e


def _read_stations(src: Source, format: str | None = None, **options) -> pd.DataFrame:
    """The channel table of `_read_inventory()`."""
    return channel_table(_read_inventory(src, format, **options))


def parse_document(data: bytes):
    """The document `seis._seis.stationxml.parse` reads, with its times."""
    doc = _sx.parse(data)
    doc.resolve_times([text_ns(t) for t in doc.time_texts()])
    return doc


def read_document(src: Source, stacklevel: int):
    """`parse_document()` of a file, or None if ObsPy must read it, for what
    the reader does not support (an error if ObsPy is not installed). Warns
    ``stacklevel`` frames above the caller of the channels that are not read."""
    from seis.io._obspy import require

    data = src.data()
    try:
        doc = parse_document(data)
    except ValueError as e:
        if not str(e).startswith("unsupported StationXML"):
            raise ValueError(f"{src.name}: {e}") from None
        require(f"{src.name}: {e}")
        return None
    warn_dropped(doc, stacklevel + 1)
    return doc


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


def document_frames(doc) -> dict[str, pd.DataFrame]:
    """The ``networks``, ``stations`` and ``channels`` of a document
    (`seis._seis.stationxml.parse`, its times resolved), a row for each by its
    index in the document: the codes, ``network_row`` and ``station_row`` (the
    rows of the network and station it is in), the coordinates and dates
    (objects; None: open)."""
    columns = doc.columns()

    def frame(kind: str, **names: str) -> pd.DataFrame:
        cols = text_arrays(columns[kind])
        out = pd.DataFrame({name: cols[key] for name, key in names.items()})
        for name in ("start", "end"):
            times = [None if t is None else ExactTime(t) for t in cols[name]]
            out[f"{name}_date"] = pd.Series(times, dtype=object)
        return out

    position = {k: k for k in ("latitude", "longitude", "elevation")}
    networks = frame("networks", network="code")
    stations = frame("stations", network_row="network", station="code", **position)
    stations["site"] = pd.Series(columns["stations"]["site_name"], dtype="str")
    channels = frame(
        "channels",
        station_row="station",
        location="location",
        channel="code",
        **position,
        depth="depth",
        azimuth="azimuth",
        dip="dip",
        sampling_rate="sample_rate",
        has_response="has_response",
        compilable="compilable",
    )

    def inside(rows: pd.DataFrame, outer: pd.DataFrame, which: str, *names: str):
        for name in names:
            rows[name] = outer[name].iloc[rows[which]].array
        return rows

    stations = inside(stations, networks, "network_row", "network")
    channels = inside(channels, stations, "station_row", "network", "station")
    return {"networks": networks, "stations": stations, "channels": channels}


def document_table(frames: dict[str, pd.DataFrame], kept: tuple | None = None):
    """The channel table of a document's `document_frames()`, or of its
    networks, stations and channels ``kept`` (indices): that of the inventory
    ObsPy reads from it (dates the table does not hold are not checked)."""
    stations, channels = frames["stations"], frames["channels"]
    if kept is not None:
        stations, channels = stations.iloc[kept[1]], channels.iloc[kept[2]]
    alone = stations[~stations.index.isin(channels["station_row"])]
    rows = pd.concat([channels, alone.rename_axis("station_row").reset_index()])
    return channel_table(rows.sort_values("station_row", kind="stable"))


def _read(src: Source, kind: str) -> pd.DataFrame:
    doc = read_document(src, 4)  # (warns at the caller of `seis.io.read_stations`)
    if doc is None:
        return _read_stations(src, "STATIONXML")  # (read, or refused, by ObsPy)
    return document_table(document_frames(doc))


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
