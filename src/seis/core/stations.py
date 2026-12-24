"""
Station tables from files, inventories or DataFrames, and the one rule that
finds the receiver of a pick.

Receivers. `StationLookup` places every pick, in every program and in
`seis.core.select.join_stations()`, by one rule: a pick is at the first
listed channel that fits its codes and is open at its time; if none fits, at
the first listed channel of its station that is open then, else at the first
listed. An empty location or channel code of a pick fits every one, and the
beginning of a code fits it (``HH`` fits ``HHZ``); a channel with just the
pick's codes comes before these. One
`seis.warnings.AdjustedWarning` names the stations where the choice
matters: the channels it was made from are more than `POSITION_TOLERANCE`
apart. Programs with one position per station take that of its first listed
channel (`first_channels()`), with such a warning too. A channel without a
latitude or longitude counts as not listed.

The receiver's elevation is the station elevation less the channel's
burial depth (`receiver_elevation()`): the sensor's position, which every
program uses. A channel without an elevation has that of another channel of
its station at its latitude and longitude, and a station without any is taken
at sea level (`at_sea_level()`).
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, TypeGuard, cast

import numpy as np
import pandas as pd

from seis.core import _warn
from seis.core._checks import check_latitudes, code_text, floats, require_columns
from seis.core._keys import is_inventory, is_path, isin, keys
from seis.core.times import _checked_ns, _scalar_ns
from seis.warnings import (
    AdjustedWarning,
    MissingStationWarning,
)

if TYPE_CHECKING:
    import obspy

    from seis.inventory import Inventory

#: Columns of a channel table. Elevation and depth are in meters; depth is
#: the burial depth of the sensor below the surface, as in StationXML.
#: ``time_min`` and ``time_max`` bound the channel's epoch
#: (``datetime64[ns]``, NaT where open).
CHANNEL_COLUMNS = [
    "network",
    "station",
    "location",
    "channel",
    "latitude",
    "longitude",
    "elevation",
    "depth",
    "time_min",
    "time_max",
]

#: Channels or epochs closer than this (m, horizontally and in receiver
#: elevation) are at one position.
POSITION_TOLERANCE = 1.0

type StationsLike = str | os.PathLike | Inventory | obspy.Inventory | pd.DataFrame

_CODES = ["network", "station", "location", "channel"]
_EPOCH = ["time_min", "time_max"]
_NAT = np.iinfo(np.int64).min
_M_PER_DEG = 6371000.0 * np.pi / 180.0
#: Picks resolved at a time against channels of several epochs.
_BATCH = 65536


def channel_table(stations: StationsLike) -> pd.DataFrame:
    """
    Return one row per channel epoch with coordinates.

    Parameters
    ----------
    stations : path, Inventory or pandas.DataFrame
        A file, read by `seis.io.read_stations()`, an inventory (seis's or ObsPy's),
        or a table with the columns ``network``, ``station``, ``latitude``,
        ``longitude`` and ``elevation`` (m), and maybe ``location``, ``channel``,
        ``depth`` (m), ``time_min`` and ``time_max``. Inventory stations without
        channels contribute one row with empty location and channel codes. A
        channel table (one this function returned) is returned as is, without a
        copy, so functions that take ``stations`` accept one built once for
        several calls.

    Returns
    -------
    pandas.DataFrame
        The columns of `CHANNEL_COLUMNS`: network, station, location,
        channel, latitude, longitude, elevation (m), depth (m, burial depth
        of the sensor, 0 where missing), time_min and time_max
        (``datetime64[ns]``, NaT where open or outside its range), one row
        per channel epoch. Rows repeating a channel and start date are
        left out, with an `seis.warnings.AdjustedWarning` if
        they are at another position.

    Raises
    ------
    TypeError
        If ``stations`` is none of these.
    ValueError
        If a column is missing, or has another name (``lat``).
    """
    if is_path(stations):
        from seis.io import read_stations  # (which imports this module)

        return read_stations(stations)
    if is_channel_table(stations):
        check_latitudes(stations, "stations", ["network", "station"])
        return stations
    return _channel_rows(stations).reset_index(drop=True)


def _channel_rows(stations: StationsLike) -> pd.DataFrame:
    """The rows of `channel_table()`; of a DataFrame, indexed by the positions
    of its rows."""
    from_document = getattr(stations, "_channel_table", None)
    if from_document is not None:  # (a `seis.Inventory`)
        return from_document()
    df = _all_rows(stations)
    repeated = df.duplicated([*_CODES, "time_min"]).to_numpy()
    if repeated.any():
        epoch = pd.MultiIndex.from_arrays(
            [keys(df, *_CODES), df["time_min"].to_numpy().view(np.int64)]
        )
        moved = _off_first(df, pd.factorize(epoch)[0])
        _warn.warn_events(
            AdjustedWarning,
            "listed twice for one epoch at different positions; the first listed kept",
            _seed_ids(df[moved & repeated]),
            noun="channel(s)",
        )
    return df[~repeated]


def _all_rows(stations: StationsLike) -> pd.DataFrame:
    """`_channel_rows()` with those of a channel and start listed again."""
    if is_inventory(stations):
        df = _obspy_rows(stations)
    elif isinstance(stations, pd.DataFrame):
        require_columns(
            stations,
            ("network", "station", "latitude", "longitude", "elevation"),
            "stations",
            CHANNEL_COLUMNS,
        )
        df = stations.reset_index(drop=True)
        for col, default in (("location", ""), ("channel", ""), ("depth", 0.0)):
            if col not in df.columns:
                df[col] = default
        for col in _EPOCH:
            if col not in df.columns:
                df[col] = None
        df = df[CHANNEL_COLUMNS]
    else:
        raise TypeError(
            "stations: must be a path, an Inventory or a DataFrame, got "
            f"{type(stations).__name__}"
        )
    for col in _CODES:
        df[col] = code_text(df[col], f"stations.{col}")
    for col in ("latitude", "longitude", "elevation"):
        df[col] = floats(df[col], f"stations.{col}")
    check_latitudes(df, "stations", ["network", "station"])
    depth = floats(df["depth"], "stations.depth")
    df["depth"] = np.where(np.isnan(depth), 0.0, depth)
    start, early_start, late_start = _bounds(df["time_min"])
    end, early_end, late_end = _bounds(df["time_max"])
    # a start before datetime64[ns] or an end after it (StationXML's 2599 or
    # 3000 for "open") is open; an epoch wholly outside it is left out
    df["time_min"] = np.where(early_start, _NAT, start).view("datetime64[ns]")
    df["time_max"] = np.where(late_end, _NAT, end).view("datetime64[ns]")
    return df[~(late_start | early_end)]


def _obspy_rows(inventory, more: tuple[str, ...] = ()) -> pd.DataFrame:
    """The columns of `channel_table()` of an ObsPy inventory, and ``more``
    attributes of its channels."""
    rows = []
    for net in inventory:
        for sta in net:
            # (a station without channels has one row, without their codes)
            for cha in sta.channels or [None]:
                of = sta if cha is None else cha
                rows.append(
                    (
                        net.code,
                        sta.code,
                        "" if cha is None else cha.location_code,
                        "" if cha is None else cha.code,
                        of.latitude,
                        of.longitude,
                        of.elevation,
                        getattr(of, "depth", None) or 0.0,
                        of.start_date,
                        of.end_date,
                        *(getattr(of, name, None) for name in more),
                    )
                )
    return pd.DataFrame(rows, columns=[*CHANNEL_COLUMNS, *more])


def orientation_table(stations) -> pd.DataFrame:
    """`channel_table()` with the ``azimuth`` (degrees clockwise from north)
    and ``dip`` (degrees down from horizontal) of each channel, NaN where
    ``stations`` have none, or several for one epoch. A file is read by
    `seis.read_inventory()`: `seis.io.read_stations()` gives no angles."""
    if is_path(stations):
        from seis.inventory import read_inventory  # (which imports this module)

        stations = read_inventory(stations)
    angles = ["azimuth", "dip"]
    if is_inventory(stations):
        stations = _obspy_rows(stations, tuple(angles))
    table = getattr(stations, "channels", stations)  # (a `seis.Inventory`)
    rows = _all_rows(table)
    require_columns(table, angles, "stations")
    rows = rows.join(table.reset_index(drop=True)[angles].astype("float64"))
    epoch = [*_CODES, "time_min"]
    of = rows.groupby(epoch, dropna=False)[angles]
    several = (of.transform("min") != of.transform("max")).any(axis=1)
    rows.loc[several, angles] = np.nan
    return rows.drop_duplicates(epoch).reset_index(drop=True)


def _after_range(value) -> bool:
    """Whether a time outside ``datetime64[ns]`` is after it."""
    if isinstance(value, np.datetime64):
        return bool(value > np.datetime64(0, "s"))
    if isinstance(value, float | int | np.number):
        return float(value) > 0
    ns = _scalar_ns(value)
    assert ns is not None  # (a missing time is not out of range)
    return ns > 0


def _bounds(values: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nanoseconds of epoch bounds (int64, NaT for missing and out of
    range) and the masks of those before and after ``datetime64[ns]``."""
    objects = values.to_numpy(dtype=object)
    try:
        ns, bad = _checked_ns(objects)
    except (TypeError, ValueError) as e:
        raise ValueError(f"stations.{values.name}: {e}") from e
    late = np.zeros(len(ns), dtype=bool)
    late[bad] = [_after_range(v) for v in objects[bad]]
    return ns, bad & ~late, late


def is_channel_table(df) -> TypeGuard[pd.DataFrame]:
    """
    Whether ``df`` is a channel table as `channel_table()` returns it:
    exactly its columns, text codes without missing values, float
    coordinates, no missing depth, ``datetime64[ns]`` epochs, one row per
    channel and start date.
    """
    if not isinstance(df, pd.DataFrame) or list(df.columns) != CHANNEL_COLUMNS:
        return False
    if not all(df[c].dtype == "str" and not df[c].hasnans for c in _CODES):
        return False
    numbers = ("latitude", "longitude", "elevation", "depth")
    if not all(df[c].dtype == "float64" for c in numbers) or df["depth"].hasnans:
        return False
    if not all(df[c].dtype == "datetime64[ns]" for c in _EPOCH):
        return False
    return not df.duplicated([*_CODES, "time_min"]).any()


def receiver_elevation(channels: pd.DataFrame) -> np.ndarray:
    """
    The elevation of the sensor of each row, where every program places the
    receiver: its ``elevation`` less its burial ``depth`` (m above sea level;
    a missing depth counts as 0, a missing elevation gives NaN, which programs
    replace first, `at_sea_level()`).
    """
    elevation = channels["elevation"].to_numpy(dtype=np.float64)
    depth = channels["depth"].to_numpy(dtype=np.float64)
    return elevation - np.where(np.isnan(depth), 0.0, depth)


def _model_top(rows: pd.DataFrame, datum) -> np.ndarray:
    """The top of the model at each row's station (m above sea level):
    ``datum``, or the station's ground, its elevation, if None."""
    if datum is None:
        return rows["elevation"].to_numpy(dtype=np.float64)
    datum = float(datum)
    if not math.isfinite(datum):
        raise ValueError(f"datum: must be finite, got {datum}")
    return np.full(len(rows), datum)


def _depth_below(top: np.ndarray, rows: pd.DataFrame) -> np.ndarray:
    """The depth of each row's receiver (`receiver_elevation()`) below the
    ``top`` of the model there (m); ``ValueError`` for one above it."""
    depth = top - receiver_elevation(rows)
    above = np.flatnonzero(depth < 0)
    if len(above):
        i = above[0]
        name = ".".join(str(rows[c].iloc[i]) for c in ("network", "station"))
        raise ValueError(
            f"station {name}'s receiver is above the model's top ({top[i]} m "
            "above sea level): give a higher datum"
        )
    return depth


def _known_elevations(channels: pd.DataFrame) -> pd.DataFrame:
    """``channels`` of a channel table, those without an elevation at the
    first one listed for their station at their latitude and longitude."""
    if not channels["elevation"].isna().any():
        return channels
    place = channels.groupby(["network", "station", "latitude", "longitude"])
    known = place["elevation"].transform("first")
    return channels.assign(elevation=channels["elevation"].fillna(known))


def _placed(channels: pd.DataFrame) -> pd.DataFrame:
    """The ``channels`` of a channel table with a finite latitude and longitude,
    with `_known_elevations()`."""
    placed = np.isfinite(channels[["latitude", "longitude"]]).all(axis=1)
    return _known_elevations(channels[placed])


def at_sea_level(rows: pd.DataFrame, names: list[str] | None = None) -> pd.DataFrame:
    """
    ``rows`` of a channel table, those without an elevation at sea level
    (`_known_elevations()` first): what every program does with the stations
    it uses. One `warn_sea_level()` names their stations, or the caller, from
    the list ``names`` they are added to.
    """
    rows = _known_elevations(rows)
    lost = rows[rows["elevation"].isna()]
    if not len(lost):
        return rows
    stations = lost["network"] + "." + lost["station"]
    if names is None:
        warn_sea_level(stations)
    else:
        names.extend(stations)
    return rows.fillna({"elevation": 0.0})


def warn_sea_level(stations: Iterable[str]) -> None:
    """One `seis.warnings.AdjustedWarning` counting ``stations``."""
    _warn.warn_events(
        AdjustedWarning,
        "without an elevation taken at sea level",
        stations,
        noun="station(s)",
    )


def _seed_ids(rows: pd.DataFrame) -> list[str]:
    return list(
        rows["network"]
        + "."
        + rows["station"]
        + "."
        + rows["location"]
        + "."
        + rows["channel"]
    )


def _xyz(rows: pd.DataFrame) -> np.ndarray:
    """``(n, 3)`` latitude, longitude and receiver elevation of rows."""
    return np.column_stack(
        [
            rows["latitude"].to_numpy(dtype=np.float64),
            rows["longitude"].to_numpy(dtype=np.float64),
            receiver_elevation(rows),
        ]
    )


def _apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Whether positions ``a`` and ``b`` (rows of `_xyz()`) are more than
    `POSITION_TOLERANCE` apart, horizontally or in elevation (a missing
    elevation is no other one)."""
    with np.errstate(invalid="ignore"):  # (non-finite values, handled below)
        dlon = (a[..., 1] - b[..., 1] + 180.0) % 360.0 - 180.0
        dx = dlon * np.cos(np.radians(a[..., 0])) * _M_PER_DEG
        dy = (a[..., 0] - b[..., 0]) * _M_PER_DEG
        far = (np.hypot(dx, dy) > POSITION_TOLERANCE) | (
            np.abs(a[..., 2] - b[..., 2]) > POSITION_TOLERANCE
        )
    # no finite latitude and longitude: one position only where they are the same
    known = np.isfinite(a[..., :2]).all(axis=-1) & np.isfinite(b[..., :2]).all(axis=-1)
    same = ((a == b) | (np.isnan(a) & np.isnan(b))).all(axis=-1)
    return np.where(known, far, ~same)


def _off_first(rows: pd.DataFrame, key) -> np.ndarray:
    """Whether each row is at another position than the first row of its
    ``key`` (an array of keys, one per row)."""
    xyz = _xyz(rows)
    code = pd.factorize(np.asarray(key), use_na_sentinel=False)[0]
    first = np.unique(code, return_index=True)[1]
    return _apart(xyz, xyz[first[code]])


def split_positions(key, rows: pd.DataFrame) -> list:
    """
    The distinct ``key`` values (one per row of ``rows``, which have
    latitude, longitude, elevation and depth) whose rows are at more than
    one position (`POSITION_TOLERANCE`), in order of first appearance.
    """
    key = np.asarray(key, dtype=object)
    return list(dict.fromkeys(key[_off_first(rows, key)]))


def warn_split_positions(key, rows: pd.DataFrame, what: str) -> None:
    """
    One `seis.warnings.AdjustedWarning` naming the ``key``
    values (one per row of ``rows``, which have latitude, longitude,
    elevation and depth) whose rows are at more than one position, for a
    program with one position per ``what`` that uses the first.
    """
    _warn.warn_events(
        AdjustedWarning,
        f"with sensors or epochs at different positions; one position per {what}, "
        "the first listed, used (to change it, leave the others out of stations)",
        [str(k).replace("\x00", ".") for k in split_positions(key, rows)],
        noun="station(s)",
    )


def first_channels(channels: pd.DataFrame, used=None) -> pd.DataFrame:
    """
    The first channel listed with coordinates for each network and station of
    a channel table: the position of programs with one position per station,
    with `warn_split_positions()` for stations whose channels or epochs are
    at different positions. With ``used``, only the stations of these
    `seis.core._keys.keys()` of network and station; without, a
    `seis.warnings.MissingStationWarning` names those without coordinates.
    """
    every, channels = channels, _placed(channels)
    key = keys(channels, "network", "station")
    if used is None:
        lost = every[~isin(keys(every, "network", "station"), key)]
        _warn.warn_events(
            MissingStationWarning,
            "without a latitude and longitude left out",
            lost["network"] + "." + lost["station"],
            noun="station(s)",
        )
    else:
        rows = isin(key, used)
        channels, key = channels[rows], key[rows]
    warn_split_positions(key, channels, "station")
    return channels.drop_duplicates(["network", "station"])


class StationLookup:
    """
    The receiver of each pick, by the one rule of this module's introduction,
    which every program and `seis.core.select.join_stations()` use.

    Parameters
    ----------
    stations : path, Inventory or pandas.DataFrame
        Anything `channel_table()` accepts.
    """

    def __init__(self, stations: StationsLike):
        ch = _placed(channel_table(stations)).reset_index(drop=True)
        #: The channels with a finite latitude and longitude.
        self.channels = ch
        self._codes = ch[["location", "channel"]].to_numpy(dtype=object)
        self._xyz = _xyz(ch)
        start = ch["time_min"].to_numpy().view(np.int64)
        end = ch["time_max"].to_numpy().view(np.int64)
        self._start = start  # (an open one is the smallest number)
        self._end = np.where(end == _NAT, np.iinfo(np.int64).max, end)
        #: The rows of each station.
        self._stations = ch.groupby(keys(ch, "network", "station")).indices

    def open_at(self, time: int) -> pd.DataFrame:
        """
        The channels whose epoch contains a time.

        Parameters
        ----------
        time : int
            Nanoseconds since 1970 (10⁻⁹ s), UTC.

        Returns
        -------
        pandas.DataFrame
            Their rows of ``self.channels``.
        """
        rows = np.arange(len(self.channels))
        return self.channels[self._inside(rows, np.array([[time]]))[0]]

    def _inside(self, rows: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Whether the epoch of each of the channels ``rows`` contains each time
        of ``t`` (a column of int64 ns)."""
        return (self._start[rows] <= t) & (t < self._end[rows])

    def _place(self, listed: np.ndarray, asked: list[str], ns: np.ndarray):
        """
        The channel for the location and channel codes ``asked`` at each time
        of ``ns`` (int64, NaT for none), of those ``listed`` for the station,
        and whether another that fits as well is elsewhere.
        """
        codes = self._codes[listed]
        begins = [list(map(str.startswith, row, asked)) for row in codes]
        # 0: the pick's own codes; 1: codes that fit; 2: any open; 3: any
        rank = np.where((codes == asked).all(axis=1), 0, 2 - np.all(begins, axis=1))
        xyz = self._xyz[listed]
        apart = _apart(xyz[:, None], xyz[None])
        t = ns[:, None]
        ranks = np.where(self._inside(listed, t) | (t == _NAT), rank, 3)
        best = ranks == ranks.min(axis=1, keepdims=True)
        first = best.argmax(axis=1)
        return listed[first], (best & apart[first]).any(axis=1)

    def resolve(self, rows: pd.DataFrame, times=None) -> np.ndarray:
        """
        The receiver of each row.

        Parameters
        ----------
        rows : pandas.DataFrame
            Rows with network, station, location and channel columns
            (missing codes count as empty).
        times : array_like, optional
            The time of each row (anything `seis.core.times.to_datetime64()`
            reads; a missing one fits every epoch).

        Returns
        -------
        numpy.ndarray
            Each row's row of ``self.channels`` (int64), -1 where its station
            has no channel with a latitude and longitude. One
            `seis.warnings.AdjustedWarning` names the stations with
            sensors at several positions and rows that do not say which.
        """
        n = len(rows)
        if times is None:
            ns = np.full(n, _NAT, dtype=np.int64)
        else:
            ns = _checked_ns(times)[0].reshape(-1)
            if len(ns) != n:
                raise ValueError(f"times: {len(ns)} values for {n} rows")
        codes = pd.DataFrame({c: code_text(rows[c], c) for c in _CODES})
        code, distinct = pd.factorize(keys(codes, *_CODES))
        order = np.argsort(code, kind="stable")
        bounds = np.searchsorted(code[order], np.arange(len(distinct) + 1))
        out = np.full(n, -1, dtype=np.int64)
        vague = []
        for i, key in enumerate(distinct):
            station, *asked = key.rsplit("\x00", 2)
            listed = self._stations.get(station)
            if listed is None:
                continue
            # in batches, so the work arrays stay small for many picks
            for start in range(bounds[i], bounds[i + 1], _BATCH):
                at = order[start : min(start + _BATCH, bounds[i + 1])]
                out[at], unsaid = self._place(listed, asked, ns[at])
                if unsaid.any():
                    vague.append(station.replace("\x00", "."))
        _warn.warn_events(
            AdjustedWarning,
            "with sensors or epochs at different positions, and data that do not "
            "say which: these are placed at the first listed channel",
            vague,
            noun="station(s)",
        )
        return out

    def join_with_positions(
        self, rows: pd.DataFrame, times=None
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """
        Rows with the coordinates of their receivers.

        Parameters
        ----------
        rows : pandas.DataFrame
            As `resolve()` takes them.
        times : array_like, optional
            As `resolve()` takes them.

        Returns
        -------
        joined : pandas.DataFrame
            A copy of ``rows`` with the latitude, longitude, elevation and
            depth of each row's receiver, NaN for none.
        receiver : numpy.ndarray
            `resolve()`'s rows of ``self.channels``.
        """
        receiver = self.resolve(rows, times)
        joined = rows.copy()
        for col in ("latitude", "longitude", "elevation", "depth"):
            # Index -1 (not found) picks the NaN appended last.
            values = self.channels[col].to_numpy(dtype=np.float64)
            joined[col] = np.append(values, np.nan)[receiver]
        return joined, receiver

    def get(
        self,
        network: str,
        station: str,
        location: str = "",
        channel: str = "",
        time=None,
    ):
        """
        The receiver of one channel.

        Parameters
        ----------
        network, station, location, channel : str
            The channel's codes (location and channel default to empty).
        time : optional
            The time (anything `seis.core.times.to_datetime64()` reads)
            that selects the channel's epoch.

        Returns
        -------
        namedtuple or None
            The receiver's row of ``self.channels``, or None if there is
            none.
        """
        rows = pd.DataFrame(
            [[network, station, location, channel]], columns=_CODES, dtype=object
        )
        pos = self.resolve(rows, None if time is None else [time])[0]
        if pos < 0:
            return None
        # itertuples gives namedtuples (the stubs say plain tuples)
        rows = cast(Iterable[Any], self.channels.iloc[[pos]].itertuples(index=False))
        return next(iter(rows))


__all__ = [
    "CHANNEL_COLUMNS",
    "POSITION_TOLERANCE",
    "StationsLike",
    "channel_table",
    "first_channels",
    "is_channel_table",
    "split_positions",
    "warn_split_positions",
]
