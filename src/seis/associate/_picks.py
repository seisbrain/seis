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
from seis.core._checks import positive, require_columns
from seis.core._keys import keys
from seis.core.geo import azimuthal_gaps, gps2dist_azimuth, metres_to_degrees
from seis.core.select import (
    NSLC,
    PHASE_CODES,
    phase_kind,
    rejected,
)
from seis.core.stations import (
    StationsLike,
    at_sea_level,
    channel_table,
    first_channels,
)
from seis.core.times import from_seconds, seconds_since, to_datetime64
from seis.core.velocity import layered_model
from seis.warnings import (
    EventSkippedWarning,
    MissingStationWarning,
    PickSkippedWarning,
    SearchEdgeWarning,
)

#: Depth ranges below this (m) were probably meant in km.
_SHORT_RANGE = 500.0


def warn_depth_edges(
    depth,
    top: float,
    bottom: float,
    within: float,
    above: bool = False,
    outer: int = 0,
) -> None:
    """
    One `seis.warnings.SearchEdgeWarning` for the events whose ``depth`` is
    ``within`` m of the ``bottom`` of the depths searched (m below sea level),
    and, where stations stand well ``above`` it, of the ``top``, and for the number
    of ``outer`` ones, at the edge of the area; or for a range so short that it was
    probably meant in km.
    """
    if 0 < bottom - top < _SHORT_RANGE:
        _warn.warn(
            SearchEdgeWarning,
            f"the depths searched span only {bottom - top:g} m; depths are in metres",
        )
        return
    n = len(depth)
    deep = int((depth >= bottom - within).sum())
    high = int((depth <= top + within).sum()) if above else 0
    ends = []
    if deep:
        ends.append(
            f"{deep} of {n} events are at the bottom of the depths searched "
            f"({bottom:.0f} m below sea level): they may be deeper, with "
            "wrong epicentres too, or false. Try a larger max_depth"
        )
    if high:
        ends.append(
            f"{high} of {n} events are at the top of the depths searched "
            f"({top:.0f} m below sea level), under stations higher up: they may be "
            "shallower. Try a smaller min_depth"
        )
    if outer:
        ends.append(
            f"{outer} of {n} events are at the edge of the area searched: they may be "
            "farther out, with wrong depths and times too, or false. Try a larger "
            "margin"
        )
    if ends:
        _warn.warn(SearchEdgeWarning, ". ".join(ends))


def constant_velocities(pair) -> tuple[float, float]:
    """The P and S velocities (m/s) of a ``velocity_model`` that is a pair, checked
    as those of a table (`seis.core.velocity.layered_model()`)."""
    if len(pair) != 2:
        raise ValueError(
            f"velocity_model: constant velocities are a pair (vp, vs), got {pair}"
        )
    vp, vs = pair
    positive("velocity_model: vp", vp)
    positive("velocity_model: vs", vs)
    layer = layered_model(0.0, vp, vs).iloc[0]
    return float(layer["vp"]), float(layer["vs"])


def relative_inputs(
    kind: np.ndarray, ns: np.ndarray, use: np.ndarray, *, midnight: bool = False
) -> tuple[np.ndarray, np.ndarray, np.datetime64]:
    """
    The times (s, 0 for picks not in ``use``) and phase codes
    (`seis.core.select.PHASE_CODES`) of picks (`prepare()`), and the
    reference the times are after: the earliest pick of ``use``, or with
    ``midnight`` the start of its day (UTC).
    """
    reference = ns[use].min() if use.any() else np.datetime64(0, "ns")
    if midnight:
        reference = reference.astype("datetime64[D]").astype("datetime64[ns]")
    seconds = np.where(use, seconds_since(ns, reference), 0.0)
    phase = np.where(kind == "S", PHASE_CODES["S"], PHASE_CODES["P"]).astype(np.int64)
    return seconds, phase, reference


def station_places(channels: pd.DataFrame) -> pd.DataFrame:
    """The ``channels`` (`seis.core.stations.first_channels()`), those without an
    elevation at sea level, with a ``key`` column, ``NET.STA``, and a new index."""
    places = at_sea_level(channels).reset_index(drop=True)
    return places.assign(key=places["network"] + "." + places["station"])


def warn_no_event(prepared: Prepared, minima: dict) -> None:
    """
    For a run without an event, one `seis.warnings.EventSkippedWarning` where the
    picks can make none: all stations' P and S picks, one each, are fewer than one of
    the ``minima`` (``min_p_picks``, ``min_s_picks``, ``min_picks``).
    """
    station, kind = prepared.station[prepared.use], prepared.kind[prepared.use]
    p, s = (len(np.unique(station[kind == phase])) for phase in "PS")
    for option, most, what in (
        ("min_p_picks", p, "P picks"),
        ("min_s_picks", s, "S picks"),
        ("min_picks", p + s, "picks"),
    ):
        if most < minima[option]:
            _warn.warn(
                EventSkippedWarning,
                f"no event: with one P and one S pick of each station there are {most} "
                f"{what}, {option} is {minima[option]}",
            )
            return


@dataclass(frozen=True)
class Prepared:
    """The picks of a pick table and their stations (`prepare()`)."""

    #: The pick table: a new index, its codes as text ("" where missing) and
    #: its times as ``datetime64[ns]``.
    picks: pd.DataFrame
    #: Each pick's phase kind ("" for other phases).
    kind: np.ndarray
    #: Whether each pick is associated: a P or S first arrival with a time, not
    #: rejected, at a station with coordinates.
    use: np.ndarray
    #: The stations with picks: the place (latitude, longitude, elevation,
    #: depth) of each ``key`` (``NET.STA``).
    stations: pd.DataFrame
    #: The row in ``stations`` of each pick (-1 for picks not in ``use``).
    station: np.ndarray


def not_rejected(picks: pd.DataFrame, usable: np.ndarray) -> np.ndarray:
    """The ``usable`` picks without the rejected ones, with one
    `seis.warnings.PickSkippedWarning` where that leaves none."""
    left = usable & ~rejected(picks)
    if usable.any() and not left.any():
        _warn.warn(PickSkippedWarning, "every P and S pick is rejected: none is left")
    return left


def prepare(picks: pd.DataFrame, stations: StationsLike) -> Prepared:
    """
    Read a pick table (network, station, phase_hint and time columns, and
    location and channel where it has them) and the stations of its usable
    picks: one station per network and station code, whatever its location
    codes, so that two sensors at one site do not count as two stations, at its
    first listed channel (`seis.core.stations.first_channels()`). One
    `seis.warnings.PickSkippedWarning` for picks that are no P or S first
    arrival or have no time, one where all others are rejected, one
    `seis.warnings.MissingStationWarning` for stations without coordinates, and
    one `seis.warnings.AdjustedWarning` for those without an elevation, taken at
    sea level. ``ValueError`` where different picks have one ``resource_id``, by
    which the arrivals find their picks.
    """
    require_columns(picks, ("network", "station", "phase_hint", "time"), "picks")
    picks = picks.reset_index(drop=True)
    for col in NSLC:
        codes = picks[col] if col in picks else pd.Series("", index=picks.index)
        picks[col] = codes.astype(object).where(codes.notna(), "").astype(str)
    kind = phase_kind(picks["phase_hint"])
    ns = to_datetime64(picks["time"])
    usable = (kind != "") & ~np.isnat(ns)
    _warn.warn_events(
        PickSkippedWarning,
        "not P or S, or without a time, left out",
        picks["phase_hint"][~usable].astype(str),
        noun="pick(s)",
        count=int((~usable).sum()),
    )
    candidate = not_rejected(picks, usable)
    key = picks["network"] + "." + picks["station"]
    wanted = keys(picks[candidate], "network", "station")
    places = station_places(first_channels(channel_table(stations), wanted))
    station = pd.Index(places["key"]).get_indexer(key).astype(np.int64)
    located = station >= 0
    _warn.warn_events(
        MissingStationWarning,
        "without coordinates left out",
        key[candidate & ~located],
        noun="station(s) with picks",
    )
    use = candidate & located
    if "resource_id" in picks:
        used = picks[["resource_id"]].assign(key=key, kind=kind, time=ns)[use]
        used = used.dropna().drop_duplicates()
        ids = used["resource_id"][used["resource_id"] != ""]
        if ids.duplicated().any():
            raise ValueError(
                "picks: different picks have one resource_id, "
                f"{ids[ids.duplicated()].iloc[0]!r}"
            )
    return Prepared(
        picks=picks.assign(time=ns),
        kind=kind,
        use=use,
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
    of ``n_picks`` picks each, with the number of their stations, and
    their azimuthal gap, and the ``event`` and ``pick`` (rows of ``prepared``)
    of each assignment, its phase, time ``residual`` (s), and epicentral
    distance (degrees) and azimuth (degrees) on the WGS84 ellipsoid.
    """
    n = len(time)
    pairs = pd.DataFrame({"event": event, "station": prepared.station[pick]})
    n_stations = np.bincount(pairs.drop_duplicates()["event"], minlength=n)
    place = prepared.stations.iloc[prepared.station[pick]]
    distance, azimuth, _ = gps2dist_azimuth(
        np.asarray(latitude)[event],
        np.asarray(longitude)[event],
        place["latitude"].to_numpy(),
        place["longitude"].to_numpy(),
    )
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
        used_station_count=n_stations.astype(float),
        azimuthal_gap=azimuthal_gaps(event, azimuth, n),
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
