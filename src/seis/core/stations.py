"""
Station tables from inventories or DataFrames, and the one rule that
finds the receiver of a pick.

Receivers. A pick's channel (network, station, location and channel
codes, and its time) is matched to the channel table by
`StationLookup`, which `seis.core.select.join_stations()` and every
program use:

1. the channel (network, station, location and channel);
2. else the location (network, station and location), for picks that
   name no channel or one the inventory lacks (those of deep-learning
   models name an instrument, such as ``HH``);
3. else the station (network and station).

The candidates are those of the first level with rows whose epoch
contains the pick's time. Where none does (UUSS, for one, labels old picks
with a location code that only later channels have), the next level's
open at that time are, with one `seis.warnings.StationPositionWarning`;
where no level has one, or the pick has no time, every candidate of the
first level is. Candidates within `POSITION_TOLERANCE` of the first one
are one position, and the first is the receiver; candidates at different
positions are ambiguous and match nothing, with one
`seis.warnings.StationPositionWarning`. Rows that repeat a channel
and its epoch start are not separate candidates: `channel_table()` keeps
the first one listed, with a `seis.warnings.StationPositionWarning`
where their positions differ, so the order of the rows decides the
receiver.

The receiver's elevation is the station elevation less the channel's
burial depth (`receiver_elevation()`): the sensor's position, which every
program uses. A channel without an elevation has that of another channel of
its station at its latitude and longitude, and a station without any is taken
at sea level (`at_sea_level()`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, NamedTuple, TypeGuard, cast

import numpy as np
import pandas as pd

from seis.core import _warn
from seis.core._checks import floats, require_columns
from seis.core._keys import is_inventory, keys
from seis.core.times import _checked_ns, _scalar_ns
from seis.warnings import MissingElevationWarning, StationPositionWarning

if TYPE_CHECKING:
    import obspy

    from seis.inventory import Inventory

#: Columns of a channel table. Elevation and depth are in meters; depth is
#: the burial depth of the sensor below the surface, as in StationXML.
#: ``start_date`` and ``end_date`` bound the channel's epoch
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
    "start_date",
    "end_date",
]

#: Channels or epochs closer than this (m, horizontally and in receiver
#: elevation) are at one position.
POSITION_TOLERANCE = 1.0

type StationsLike = Inventory | obspy.Inventory | pd.DataFrame

_CODES = ["network", "station", "location", "channel"]
_EPOCH = ["start_date", "end_date"]
_NAT = np.iinfo(np.int64).min
_M_PER_DEG = 6371000.0 * np.pi / 180.0
#: Picks resolved at a time against channels of several epochs.
_BATCH = 65536


def channel_table(stations: StationsLike) -> pd.DataFrame:
    """
    Return one row per channel epoch with coordinates.

    Parameters
    ----------
    stations : seis.Inventory, obspy.Inventory or pandas.DataFrame
        An Inventory (seis's or ObsPy's) or a DataFrame with network, station, latitude,
        longitude and elevation (m) columns, and optionally location,
        channel, depth, start_date and end_date. Inventory stations without
        channels contribute one row with empty location and channel codes.
        A channel table (one this function returned) is returned as is,
        without a copy, so functions that take ``stations`` accept one
        built once for several calls.

    Returns
    -------
    pandas.DataFrame
        The columns of `CHANNEL_COLUMNS`: network, station, location,
        channel, latitude, longitude, elevation (m), depth (m, burial depth
        of the sensor, 0 where missing), start_date and end_date
        (``datetime64[ns]``, NaT where open or outside its range), one row
        per channel epoch. Rows repeating a channel and start date are
        left out, with a `seis.warnings.StationPositionWarning` if
        they are at another position.

    Raises
    ------
    TypeError
        If ``stations`` is neither an Inventory nor a DataFrame.
    """
    if is_channel_table(stations):
        return stations
    return _channel_rows(stations).reset_index(drop=True)


def _channel_rows(stations: StationsLike) -> pd.DataFrame:
    """The rows of `channel_table()`; of a DataFrame, indexed by the positions
    of its rows."""
    from_document = getattr(stations, "_channel_table", None)
    if from_document is not None:  # (a `seis.Inventory`)
        table = from_document()
        if table is not None:
            return table
    df = _all_rows(stations)
    repeated = df.duplicated([*_CODES, "start_date"]).to_numpy()
    if repeated.any():
        epoch = pd.MultiIndex.from_arrays(
            [keys(df, *_CODES), df["start_date"].to_numpy().view(np.int64)]
        )
        moved = _off_first(df, pd.factorize(epoch)[0])
        _warn.warn_events(
            StationPositionWarning,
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
        raise TypeError("stations: must be an Inventory or a pandas DataFrame")
    for col in _CODES:
        df[col] = df[col].astype(object).where(df[col].notna(), "").astype(str)
    for col in ("latitude", "longitude", "elevation"):
        df[col] = floats(df[col], f"stations.{col}")
    depth = floats(df["depth"], "stations.depth")
    df["depth"] = np.where(np.isnan(depth), 0.0, depth)
    start, early_start, late_start = _bounds(df["start_date"])
    end, early_end, late_end = _bounds(df["end_date"])
    # a start before datetime64[ns] or an end after it (StationXML's 2599 or
    # 3000 for "open") is open; an epoch wholly outside it is left out
    df["start_date"] = np.where(early_start, _NAT, start).view("datetime64[ns]")
    df["end_date"] = np.where(late_end, _NAT, end).view("datetime64[ns]")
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


def orientation_table(inventory) -> pd.DataFrame:
    """`channel_table()` with the ``azimuth`` (degrees clockwise from north)
    and ``dip`` (degrees down from horizontal) of each channel, NaN where the
    inventory has none, or several for one epoch."""
    angles = ["azimuth", "dip"]
    if is_inventory(inventory):
        inventory = _obspy_rows(inventory, tuple(angles))
    table = getattr(inventory, "channels", inventory)  # (a `seis.Inventory`)
    if not isinstance(table, pd.DataFrame):
        raise TypeError(
            "inventory: must be an Inventory or a DataFrame of channels, got "
            f"{inventory!r:.60}; read a file first, with seis.read_inventory(path)"
        )
    require_columns(table, angles, "inventory")
    table = table.reset_index(drop=True)
    rows = _all_rows(table).join(table[angles].astype("float64"))
    epoch = [*_CODES, "start_date"]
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
    ns, bad = _checked_ns(objects)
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
    return not df.duplicated([*_CODES, "start_date"]).any()


def receiver_elevation(channels: pd.DataFrame) -> np.ndarray:
    """
    The elevation of each row's sensor: its ``elevation`` less its burial
    ``depth`` (m above sea level; a missing depth counts as 0, a missing
    elevation gives NaN, which programs replace first, `at_sea_level()`).

    Every program places receivers at this elevation. Programs with one
    elevation per station take it from the station's first channel
    (`first_channels()`), except HypoDD, which takes the receiver of the
    station's first datum.

    Parameters
    ----------
    channels : pandas.DataFrame
        Rows with ``elevation`` and ``depth`` columns, such as a channel
        table (`channel_table()`) or picks joined to it
        (`seis.core.select.join_stations()`).

    Returns
    -------
    numpy.ndarray
        Elevations in m (float64).

    Notes
    -----
    The receiver elevation is

    $$
    e_r = e - d,
    $$

    with $e$ the ``elevation`` (m above sea level) and $d$ the burial
    ``depth`` (m, positive down; 0 where missing). On the depth axis of
    velocity models and grids (m below sea level) the receiver is at
    $z_r = -e_r = d - e$. See
    [About the shared methods](../about/shared_methods.qmd).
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
    """One `seis.warnings.MissingElevationWarning` counting ``stations``."""
    _warn.warn_events(
        MissingElevationWarning,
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
    One `seis.warnings.StationPositionWarning` naming the ``key``
    values (one per row of ``rows``, which have latitude, longitude,
    elevation and depth) whose rows are at more than one position, for a
    program with one position per ``what`` that uses the first.
    """
    _warn.warn_events(
        StationPositionWarning,
        f"with channels or epochs at different positions; one position per "
        f"{what}, the first listed, used",
        [str(k).replace("\x00", ".") for k in split_positions(key, rows)],
        noun="station(s)",
    )


def first_channels(channels: pd.DataFrame) -> pd.DataFrame:
    """
    The first channel listed for each network and station of a channel
    table: the position of programs with one position per station, with
    `warn_split_positions()` for stations whose channels or epochs are
    at different positions.
    """
    channels = _known_elevations(channels)
    warn_split_positions(keys(channels, "network", "station"), channels, "station")
    return channels.drop_duplicates(["network", "station"])


def station_table(stations: StationsLike) -> pd.DataFrame:
    """
    Return one row per network and station.

    The coordinates are those of the first channel listed for the station;
    a station with channels or epochs at different positions gives a
    `seis.warnings.StationPositionWarning`.

    Parameters
    ----------
    stations : seis.Inventory, obspy.Inventory or pandas.DataFrame
        Anything `channel_table()` accepts.

    Returns
    -------
    pandas.DataFrame
        Columns network, station, latitude, longitude and elevation (m).
    """
    out = first_channels(channel_table(stations))
    return out[
        ["network", "station", "latitude", "longitude", "elevation"]
    ].reset_index(drop=True)


class _Found(NamedTuple):
    """What `StationLookup._find()` gives for each row it is asked for."""

    #: The row of the channel table, -1 where none matches or several do.
    receiver: np.ndarray
    #: Whether the candidates are at several positions.
    several: np.ndarray
    #: Whether the candidates are of a less specific level than the codes'.
    fell_back: np.ndarray
    #: Whether the channel table has the row's own channel.
    listed: np.ndarray
    #: The time (int64 ns, NaT for none).
    time: np.ndarray
    #: The distinct channels (NUL-joined codes), and that of each row.
    keys: list[str]
    code: np.ndarray

    def named(self, rows: np.ndarray, n: int = 4) -> list[str]:
        """The distinct channels of the rows ``rows`` (a mask), by their
        first ``n`` codes."""
        of_rows = (self.keys[i].split("\x00")[:n] for i in np.unique(self.code[rows]))
        return list(dict.fromkeys(map(".".join, of_rows)))


class StationLookup:
    """
    The receiver of each pick: the channel table row of its channel, else
    of its location, else of its station, the epoch containing its time
    (the rule of this module's introduction). Every program and
    `seis.core.select.join_stations()` use it.

    Parameters
    ----------
    stations : seis.Inventory, obspy.Inventory or pandas.DataFrame
        Anything `channel_table()` accepts.
    """

    def __init__(self, stations: StationsLike):
        self.channels = _known_elevations(channel_table(stations))
        ch = self.channels
        #: Whether each channel has a finite latitude and longitude.
        self.located = np.isfinite(ch[["latitude", "longitude"]]).all(axis=1).to_numpy()
        self._xyz = _xyz(ch)
        start = ch["start_date"].to_numpy().view(np.int64)
        end = ch["end_date"].to_numpy().view(np.int64)
        self._start = np.where(start == _NAT, _NAT, start)
        self._end = np.where(end == _NAT, np.iinfo(np.int64).max, end)
        self._levels = []
        for n in (4, 3, 2):
            groups: dict[str, list[int]] = {}
            for i, k in enumerate(keys(ch, *_CODES[:n])):
                groups.setdefault(k, []).append(i)
            self._levels.append({k: np.array(v) for k, v in groups.items()})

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

    def _candidates(self, key: tuple[str, ...]) -> list[np.ndarray]:
        """The candidate rows of each level with rows (channel, location,
        station), most specific first; each level holds the next."""
        found = (
            groups.get("\x00".join(key[:n]))
            for n, groups in zip((4, 3, 2), self._levels, strict=True)
        )
        return [c for c in found if c is not None]

    def _inside(self, cands: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Whether the epoch of each candidate contains each time of
        ``t`` (a column of int64 ns, NaT for none)."""
        return (self._start[cands] <= t) & (t < self._end[cands]) & (t != _NAT)

    def _first_of(
        self, cands: np.ndarray, inside: np.ndarray, one_place: bool
    ) -> np.ndarray:
        """The first candidate of each row of ``inside``, -1 where the
        candidates it holds are at several positions."""
        first = np.argmax(inside, axis=1)
        found = cands[first]
        if not one_place:
            xyz = self._xyz[cands]
            moved = inside & _apart(xyz[None, :, :], xyz[first][:, None, :])
            found = np.where(moved.any(axis=1), -1, found)
        return found

    def _pick(
        self, levels: list[np.ndarray], ns: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The row for each time of ``ns`` (int64, NaT missing) and whether
        it came from a less specific level than the first. The candidates
        of the first level whose epoch contains the time; where none
        does, those of the next level (location, then station) that do;
        where no level has one (or no time is given), every candidate of
        the first level. -1 where the candidates kept are at several
        positions.
        """
        out = np.empty(len(ns), dtype=np.int64)
        fell_back = np.zeros(len(ns), dtype=bool)
        if len(levels[-1]) == 1:  # one row in all: nothing to choose
            out[:] = levels[-1][0]
            return out, fell_back
        # every pair within the tolerance (not only each to the first,
        # which may not be the one open at the time)
        one_place = [
            not _apart(self._xyz[c][:, None, :], self._xyz[c][None, :, :]).any()
            for c in levels
        ]
        # in batches, so the work arrays stay small for many picks
        for at in range(0, len(ns), _BATCH):
            t = ns[at : at + _BATCH, None]
            found = np.full(len(t), -1, dtype=np.int64)
            done = np.zeros(len(t), dtype=bool)
            for depth, (cands, same) in enumerate(zip(levels, one_place, strict=True)):
                inside = self._inside(cands, t)
                now = inside.any(axis=1) & ~done
                if now.any():
                    found[now] = self._first_of(cands, inside[now], same)
                    fell_back[at : at + _BATCH][now] = depth > 0
                    done |= now
            rest = ~done
            if rest.any():
                every = np.ones((int(rest.sum()), len(levels[0])), dtype=bool)
                found[rest] = self._first_of(levels[0], every, one_place[0])
            out[at : at + _BATCH] = found
        return out, fell_back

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
            reads; missing values allowed), which selects the channel's
            epoch.

        Returns
        -------
        numpy.ndarray
            Each row's row of ``self.channels`` (int64), -1 where none
            matches, the one that does has no finite latitude and
            longitude, or the candidates are at several positions (those
            give one `seis.warnings.StationPositionWarning`). A row whose
            channel and location have no epoch at its time, but its
            station has, gets the station's receiver at that time, with
            one `seis.warnings.StationPositionWarning`.
        """
        found = self._find(rows, times)
        missing = found.time == _NAT
        _warn.warn_events(
            StationPositionWarning,
            "match channels or epochs at different positions (give the "
            "pick times, or an inventory of one epoch); left without "
            "coordinates",
            found.named(found.several & missing),
            noun="channel(s)",
        )
        _warn.warn_events(
            StationPositionWarning,
            "match channels or epochs at different positions at the pick "
            "time, or, where no epoch holds it, at any time (correct the "
            "inventory's epochs); left without coordinates",
            found.named(found.several & ~missing),
            noun="channel(s)",
        )
        self._warn_fell_back(found, ~found.several)
        located = np.append(self.located, False)[found.receiver]
        return np.where(located, found.receiver, -1)

    def _warn_fell_back(self, found: _Found, used: np.ndarray) -> None:
        _warn.warn_events(
            StationPositionWarning,
            "have no epoch at the pick time; the station's channels open "
            "then give the position",
            found.named(found.fell_back & used),
            noun="channel(s)",
        )

    def _resolve_by_station(self, rows: pd.DataFrame, times=None) -> np.ndarray:
        """
        `resolve()` for a program with one position per station, which needs
        no channel's position to use a row: a row whose codes or time fit
        several positions, or only a channel without coordinates that is not
        its own, gets the station's first listed channel with coordinates,
        with one `seis.warnings.StationPositionWarning` naming the
        stations. -1 only where the row's own channel, or every channel of
        the station, has no finite latitude and longitude, and where the
        station is not listed. A time outside the epochs of the row's own
        channel falls back to the station, as in `resolve()`.
        """
        found = self._find(rows, times)
        located = np.append(self.located, False)[found.receiver]
        self._warn_fell_back(found, located)
        own = found.listed & ~found.fell_back & ~found.several
        first = np.full(len(found.keys), -1)
        for i, key in enumerate(found.keys):
            channels = self._levels[2].get("\x00".join(key.split("\x00")[:2]), [])
            first[i] = next((c for c in channels if self.located[c]), -1)
        first = first[found.code]
        placed = ~located & ~own & (first >= 0)
        _warn.warn_events(
            StationPositionWarning,
            "have channels or epochs at different positions, and data whose codes "
            "or time do not say which; these data are used at the station's first "
            "listed channel with coordinates",
            found.named(placed, 2),
            noun="station(s)",
        )
        return np.where(located, found.receiver, np.where(placed, first, -1))

    def _find(self, rows: pd.DataFrame, times) -> _Found:
        """The candidates of `resolve()`, without its warnings."""
        n = len(rows)
        if times is None:
            ns = np.full(n, _NAT, dtype=np.int64)
        else:
            ns = _checked_ns(times)[0].reshape(-1)
            if len(ns) != n:
                raise ValueError(f"times: {len(ns)} values for {n} rows")
        codes = rows[_CODES].astype(object).where(rows[_CODES].notna(), "")
        code, distinct = pd.factorize(keys(codes, *_CODES))
        out = np.full(n, -1, dtype=np.int64)
        order = np.argsort(code, kind="stable")
        bounds = np.searchsorted(code[order], np.arange(len(distinct) + 1))
        several, fell_back = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        listed = np.zeros(n, dtype=bool)
        for i, key in enumerate(distinct):
            levels = self._candidates(tuple(key.split("\x00")))
            if not levels:
                continue
            at = order[bounds[i] : bounds[i + 1]]
            out[at], fell_back[at] = self._pick(levels, ns[at])
            several[at] = out[at] < 0
            listed[at] = key in self._levels[0]
        return _Found(out, several, fell_back, listed, ns, list(distinct), code)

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
            none (or the candidates are at several positions).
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
    "StationLookup",
    "StationsLike",
    "channel_table",
    "first_channels",
    "is_channel_table",
    "receiver_elevation",
    "split_positions",
    "station_table",
    "warn_split_positions",
]
