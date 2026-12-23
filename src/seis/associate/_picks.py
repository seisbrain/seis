"""
What the association programs share: their picks and stations read from a
pick table and an inventory, and the event tables of their events.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import require_columns
from seis.core.geo import gps2dist_azimuth, metres_to_degrees
from seis.core.select import (
    NSLC,
    PHASE_CODES,
    phase_kind,
    rejected,
    seed_ids,
    warn_rejected,
)
from seis.core.stations import (
    StationLookup,
    StationsLike,
    at_sea_level,
    split_positions,
)
from seis.core.times import from_seconds, seconds_since, to_datetime64
from seis.warnings import SearchEdgeWarning, SeisWarning, StationPositionWarning

#: Depth ranges below this (m) were probably meant in km.
_SHORT_RANGE = 500.0


def warn_depth_edges(
    depth, name: str, top: float, bottom: float, within: float, above: bool = False
) -> None:
    """
    One `seis.warnings.SearchEdgeWarning` for the events whose ``depth`` is
    ``within`` m of the ``bottom`` of the depths searched (m below sea level),
    and, where stations stand well ``above`` it, of the ``top``; or for a range so
    short that it was probably meant in km. ``name`` is the setting to change.
    """
    if 0 < bottom - top < _SHORT_RANGE:
        _warn.warn(
            SearchEdgeWarning,
            f"{name} spans only {bottom - top:g} m; depths are in metres",
        )
        return
    n = len(depth)
    deep = int((depth >= bottom - within).sum())
    high = int((depth <= top + within).sum()) if above else 0
    ends = []
    if deep:
        ends.append(
            f"{deep} of {n} events are at the bottom of the depths searched "
            f"({bottom:.0f} m below sea level): they may be deeper, and their "
            "epicentres are then wrong too"
        )
    if high:
        ends.append(
            f"{high} of {n} events are at the top of the depths searched "
            f"({top:.0f} m below sea level), under stations higher up: they may be "
            "shallower"
        )
    if ends:
        _warn.warn(SearchEdgeWarning, f"{'; '.join(ends)}. Give a larger {name}")


def usable_picks(hints, times) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The phase kind (`seis.core.select.phase_kind()`), the time
    (`seis.core.times.to_datetime64()`) and whether each pick can be
    associated (a P or S first arrival with a time).
    """
    kind = phase_kind(hints)
    ns = to_datetime64(times)
    return kind, ns, (kind != "") & ~np.isnat(ns)


def unique_ids(ids) -> pd.Index:
    """The station ids as an index, which gives a pick's station row;
    ``ValueError`` for repeated ones."""
    index = pd.Index(ids)
    if index.has_duplicates:
        dup = sorted(set(index[index.duplicated()].astype(str)))
        raise ValueError(f"station ids must be unique; repeated: {dup}")
    return index


def relative_inputs(
    kind: np.ndarray, ns: np.ndarray, use: np.ndarray, *, midnight: bool = False
) -> tuple[np.ndarray, np.ndarray, np.datetime64]:
    """
    The times (s, 0 for picks not in ``use``) and phase codes
    (`seis.core.select.PHASE_CODES`) of picks (`usable_picks()`), and the
    reference the times are after: the earliest pick of ``use``, or with
    ``midnight`` the start of its day (UTC).
    """
    reference = ns[use].min() if use.any() else np.datetime64(0, "ns")
    if midnight:
        reference = reference.astype("datetime64[D]").astype("datetime64[ns]")
    seconds = np.where(use, seconds_since(ns, reference), 0.0)
    phase = np.where(kind == "S", PHASE_CODES["S"], PHASE_CODES["P"]).astype(np.int64)
    return seconds, phase, reference


def station_places(channels: pd.DataFrame, is_open=None) -> pd.DataFrame:
    """
    The one place of each network and station code in the ``channels`` of a
    `seis.core.stations.StationLookup`, whatever their order: the row of its first
    location code (then epoch and channel code), of those with coordinates and,
    if there are any, open (``is_open``, one bool per row). With a ``key`` column,
    ``NET.STA``, and a new index.
    """
    rows = channels.reset_index(drop=True)
    rows["key"] = rows["network"] + "." + rows["station"]
    lost = ~np.isfinite(rows[["latitude", "longitude"]]).all(axis=1)
    closed = False if is_open is None else ~np.asarray(is_open)
    ranked = rows.assign(lost=lost, closed=closed).sort_values(
        ["lost", "closed", "location", "start_date", "channel"], na_position="first"
    )
    first = ranked.drop_duplicates("key").index.sort_values()
    return rows.loc[first].reset_index(drop=True)


def warn_places(places: pd.DataFrame, receivers: pd.DataFrame) -> None:
    """
    One `seis.warnings.StationPositionWarning` naming the stations with
    ``receivers`` (rows with network, station and position) elsewhere than their
    `station_places()`, and the location code of the place used.
    """
    names = places["key"] + " (location '" + places["location"] + "')"
    names.index = places["key"]
    rows = pd.concat([places, receivers], ignore_index=True)
    _warn.warn_events(
        StationPositionWarning,
        "with sensors or epochs at different positions; one position per station "
        "used, that of the location code given (leave the others out of the "
        "stations to change it)",
        split_positions(names[rows["network"] + "." + rows["station"]], rows),
        noun="station(s)",
    )


@dataclass(frozen=True)
class Prepared:
    """The picks of a pick table and their stations (`prepare()`)."""

    #: The pick table: a new index, its codes as text ("" where missing) and
    #: its times as ``datetime64[ns]``.
    picks: pd.DataFrame
    #: Each pick's phase kind ("" for other phases).
    kind: np.ndarray
    #: Whether each pick is a P or S first arrival with a time.
    usable: np.ndarray
    #: Whether it has coordinates too, and was not rejected: the picks to
    #: associate.
    use: np.ndarray
    #: The latitude and longitude of each pick's receiver (NaN for none).
    latitude: np.ndarray
    longitude: np.ndarray
    #: The stations with picks: the place (latitude, longitude, elevation,
    #: depth) of each ``key`` (``NET.STA``, `station_places()`).
    stations: pd.DataFrame
    #: The row in ``stations`` of each pick (-1 for picks not in ``use``).
    station: np.ndarray


def prepare(
    picks: pd.DataFrame, stations: StationsLike, missing: type[SeisWarning]
) -> Prepared:
    """
    Read a pick table (network, station, location, channel, phase_hint and
    time columns) and the stations of its usable picks: one station per
    network and station code, whatever its location codes, so that two
    sensors at one site do not count as two stations. Usable picks at
    stations without coordinates (`seis.core.stations.StationLookup`) give
    one ``missing`` warning, stations whose picks have receivers elsewhere
    than their place (`station_places()`, of the channels open between their
    first and last pick) one `seis.warnings.StationPositionWarning`, and
    those without an elevation, taken at sea level, one
    `seis.warnings.MissingElevationWarning`. Rejected picks are not
    associated, with one `seis.warnings.PickSkippedWarning`.
    """
    require_columns(picks, (*NSLC, "phase_hint", "time"), "picks")
    picks = picks.reset_index(drop=True)
    for col in NSLC:
        picks[col] = picks[col].astype(object).where(picks[col].notna(), "").astype(str)
    kind, ns, usable = usable_picks(picks["phase_hint"], picks["time"])
    lookup = StationLookup(stations)
    joined, receiver = lookup.join_with_positions(picks, picks["time"])
    located = receiver >= 0
    bad = rejected(picks)
    warn_rejected(seed_ids(picks[usable & bad]))
    candidate = usable & ~bad
    key = picks["network"] + "." + picks["station"]
    _warn.warn_events(
        missing,
        "without coordinates left out",
        key[candidate & ~located],
        noun="station(s) with picks",
    )
    use = candidate & located
    times = pd.Series(ns[use]).groupby(key[use].to_numpy()).agg(["min", "max"])
    channels = lookup.channels
    span = times.reindex(channels["network"] + "." + channels["station"])
    is_open = ~(
        (channels["start_date"].to_numpy() > span["max"].to_numpy())
        | (channels["end_date"].to_numpy() < span["min"].to_numpy())
    )
    places = station_places(channels, is_open).set_index("key", drop=False)
    places = places.loc[key[use].unique()].reset_index(drop=True)
    warn_places(places, joined[use])
    places = at_sea_level(places)
    station = pd.Index(places["key"]).get_indexer(key).astype(np.int64)
    return Prepared(
        picks=picks.assign(time=ns),
        kind=kind,
        usable=usable,
        use=use,
        latitude=joined["latitude"].to_numpy(dtype=np.float64),
        longitude=joined["longitude"].to_numpy(dtype=np.float64),
        stations=places,
        station=np.where(use, station, -1),
    )


def new_associations(
    program: str,
    prepared: Prepared,
    reference: np.datetime64,
    *,
    time,
    latitude,
    longitude,
    depth,
    n_picks,
    event: np.ndarray,
    pick: np.ndarray,
    residual,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """
    The origins and the arrivals of the events of ``program``, for
    `seis.core.tables.new_events()`: origin rows
    (`seis.core.tables.new_rows()`) at ``time`` (s after ``reference``),
    ``latitude``, ``longitude`` (degrees) and ``depth`` (m below sea level)
    of ``n_picks`` picks each, with the number of their stations, and the
    ``event`` and ``pick`` (rows of ``prepared``) of each assignment, its
    phase, time ``residual`` (s), and epicentral distance (degrees) and
    azimuth (degrees) on the WGS84 ellipsoid.
    """
    n = len(time)
    pairs = pd.DataFrame({"event": event, "station": prepared.station[pick]})
    n_stations = np.bincount(pairs.drop_duplicates()["event"], minlength=n)
    origins = T.new_rows(
        "origins",
        program,
        time=from_seconds(time, reference),
        latitude=latitude,
        longitude=longitude,
        depth=depth,
        evaluation_mode=["automatic"] * n,
        associated_phase_count=np.asarray(n_picks, dtype=float),
        used_phase_count=np.asarray(n_picks, dtype=float),
        associated_station_count=n_stations.astype(float),
    )
    distance, azimuth, _ = gps2dist_azimuth(
        np.asarray(latitude)[event],
        np.asarray(longitude)[event],
        prepared.latitude[pick],
        prepared.longitude[pick],
    )
    arrivals = {
        "arrival_origin": event,
        "arrival_pick": pick,
        "phase": prepared.kind[pick],
        "time_residual": residual,
        "distance": metres_to_degrees(distance),
        "azimuth": np.asarray(azimuth, dtype=float),
    }
    return origins, arrivals
