"""
FDSN StationXML, read into a channel table (`seis.core.stations.channel_table()`)
and written by Rust (an ObsPy inventory by ObsPy). ``seis.read_inventory`` reads
inventories with this reader. ObsPy reads and writes its other inventory formats
(``SC3ML``, ``STATIONTXT``, ...) where ``file_format`` names one.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

import pandas as pd

from seis._seis import stationxml as _sx
from seis.core import _warn
from seis.core._checks import require_columns
from seis.core._keys import is_inventory
from seis.core.stations import CHANNEL_COLUMNS, _channel_rows, channel_table
from seis.core.times import ExactTime, text_ns
from seis.io._format import Format
from seis.io._source import Source, text_arrays, write_bytes
from seis.warnings import MissingStationWarning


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

    names = [*_CHANNEL_VALUES, "site"]
    require_columns(stations, (), "stations", (*CHANNEL_COLUMNS, *names))
    table = _channel_rows(stations)
    codes = ["network", "station", "location", "channel"]
    table = table.assign(**{c: table[c].str.strip() for c in codes})
    more = stations.reindex(columns=names).iloc[table.index]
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
    start, end = row.time_min, row.time_max
    return (
        None if pd.isna(start) else start.value,
        None if pd.isna(end) else end.value,
    )


def _write_inventory(stations, path, format: str) -> None:
    """Write ``stations`` (an Inventory or a station table) with ObsPy's
    ``format`` writer to ``path`` (atomically) or a binary file object."""
    from seis.inventory import Inventory
    from seis.io._obspy import obspy_bytes

    if not is_inventory(stations):
        if not isinstance(stations, Inventory):
            stations = Inventory.from_table(stations)
        stations = stations.to_obspy()
    write_bytes(path, obspy_bytes(stations, format, "stations"))


def _read_inventory(src: Source, format: str | None = None):
    """The ``obspy.Inventory`` of a file read by ObsPy (``format`` None:
    detected)."""
    import obspy

    from seis.io._obspy import on_disk

    try:
        with on_disk(src) as path:
            return obspy.read_inventory(path, format)
    except Exception as e:  # (ObsPy's readers raise many kinds)
        what = format or "an inventory"
        raise ValueError(f"{src.name}: not readable as {what}: {e}") from e


def _read_stations(src: Source, format: str | None = None) -> pd.DataFrame:
    """The channel table of `_read_inventory()`."""
    return channel_table(_read_inventory(src, format))


def parse_document(data: bytes):
    """The document `seis._seis.stationxml.parse` reads, with its times."""
    doc = _sx.parse(data)
    doc.resolve_times([text_ns(t) for t in doc.time_texts()])
    return doc


def read_document(src: Source):
    """`parse_document()` of a file, or None if ObsPy must read it, for what
    the reader does not support (an error if ObsPy is not installed). One
    warning names the channels that are not read."""
    from seis.io._obspy import require

    data = src.data()
    try:
        doc = parse_document(data)
    except ValueError as e:
        if not str(e).startswith("unsupported StationXML"):
            raise ValueError(f"{src.name}: {e}") from None
        require(f"{src.name}: {e}")
        return None
    _warn.warn_events(
        MissingStationWarning,
        "without a latitude, longitude, elevation or depth in the file left out",
        [f"{sta}.{loc or ''}.{code}" for loc, code, sta in doc.dropped()],
        noun="channel(s)",
    )
    return doc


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
        for name, end in (("time_min", "start"), ("time_max", "end")):
            times = [None if t is None else ExactTime(t) for t in cols[end]]
            out[name] = pd.Series(times, dtype=object)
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
    doc = read_document(src)
    if doc is None:
        return _read_stations(src, "STATIONXML")  # (read, or refused, by ObsPy)
    return document_table(document_frames(doc))


def _write(stations, dest, kind: str) -> None:
    from seis.inventory import Inventory

    if isinstance(stations, Inventory):
        stations.write(dest)
    elif is_inventory(stations):
        _write_inventory(stations, dest, "STATIONXML")
    else:
        write_bytes(dest, _document(stations))


def _sniff(src: Source, kind: str | None) -> bool:
    from seis.io._obspy import xml_root

    return xml_root(src) == "fdsnstationxml"


_FORMATS = (
    Format(
        name="stationxml",
        description="FDSN StationXML 1.0-1.2 inventories",
        reads=("stations",),
        writes=("stations",),
        read=_read,
        write=_write,
        sniff=_sniff,
        extensions=(".xml",),
    ),
)
