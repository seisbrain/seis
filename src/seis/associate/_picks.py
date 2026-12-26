"""
What the association programs share: their picks and stations read from a
pick table and an inventory, the event tables of their events, and their result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import code_text, positive
from seis.core._keys import keys
from seis.core.earth import LayeredModel, model_for
from seis.core.geo import azimuthal_gaps, gps2dist_azimuth, metres_to_degrees
from seis.core.select import (
    NSLC,
    PHASE_CODES,
    check_picks,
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
    of ``outer`` ones, at the edge of the area; and for a range so short that it was
    probably meant in km. In one shorter than a box of the search, twice ``within``,
    all events get the same depth, and none counts as at an end.
    """
    n, span, box = len(depth), bottom - top, 2 * within
    deep = int((depth >= bottom - within).sum()) if span >= box else 0
    high = int((depth <= top + within).sum()) if above and span >= box else 0
    ends = []
    if span < max(box, _SHORT_RANGE):
        less = f", less than the search tells apart ({box:g} m)" if span < box else ""
        ends.append(
            f"the depths searched span only {span:g} m{less}; depths are in metres"
        )
    if deep:
        ends.append(
            f"{deep} of {n} events are at the bottom of the depths searched "
            f"({bottom:.0f} m below sea level): they may be deeper, with "
            "wrong epicentres too, or false. Try a larger depth_max"
        )
    if high:
        ends.append(
            f"{high} of {n} events are at the top of the depths searched "
            f"({top:.0f} m below sea level), under stations higher up: they may be "
            "shallower. Try a smaller depth_min"
        )
    if outer:
        ends.append(
            f"{outer} of {n} events are at the edge of the area searched: they may be "
            "farther out, with wrong depths and times too, or false. Try a larger "
            "margin"
        )
    if ends:
        _warn.warn(SearchEdgeWarning, ". ".join(ends))


def layers_or_velocities(
    program: str, velocity_model, velocity_p, velocity_s
) -> LayeredModel | tuple[float, float]:
    """The layers that a user gave to a ``program``, or the P and S velocity (m/s)
    given in place of them, checked as those of a layer."""
    both = velocity_p is not None, velocity_s is not None
    if both != (velocity_model is None,) * 2:
        raise ValueError("give either a velocity_model or velocity_p and velocity_s")
    if velocity_model is not None:
        return model_for(program, velocity_model)
    vp, vs = positive("velocity_p", velocity_p), positive("velocity_s", velocity_s)
    LayeredModel(depth_min=0, vp=vp, vs=vs)  # (refuses km/s and vs above vp)
    return vp, vs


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
    the ``minima`` (``min_p_picks``, ``min_s_picks``, ``min_p_and_s_picks``,
    ``min_picks``).
    """
    station, kind = prepared.station[prepared.use], prepared.kind[prepared.use]
    with_p, with_s = (set(station[kind == phase]) for phase in "PS")
    p, s = len(with_p), len(with_s)
    for option, most, what in (
        ("min_p_picks", p, "P picks"),
        ("min_s_picks", s, "S picks"),
        ("min_p_and_s_picks", len(with_p & with_s), "stations with both"),
        ("min_picks", p + s, "picks"),
    ):
        if most < minima[option]:
            _warn.warn(
                EventSkippedWarning,
                f"no event: with one P and one S pick of each station there are {most} "
                f"{what}, {option} is {minima[option]}",
            )
            return


class Association(NamedTuple):
    """What the ``associate()`` of an association program finds."""

    #: The events, each with an origin and its picks.
    catalog: T.EventTables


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
    location, channel and resource_id where it has them; events that it names
    already are not read) and the stations of its usable picks: one station per
    network and station code, whatever its location codes, so that two sensors at
    one site do not count as two stations, at its first listed channel
    (`seis.core.stations.first_channels()`). One
    `seis.warnings.PickSkippedWarning` for picks that are no P or S first
    arrival or have no time, one where all others are rejected, one
    `seis.warnings.MissingStationWarning` for stations without coordinates, and
    one `seis.warnings.AdjustedWarning` for those without an elevation, taken at
    sea level. ``ValueError`` where different picks have one ``resource_id``, by
    which the arrivals find their picks.
    """
    check_picks(picks)
    _warn.if_none(picks, "picks: there are none", PickSkippedWarning)
    picks = picks.drop(columns="event_id", errors="ignore").reset_index(drop=True)
    for col in (*NSLC, "resource_id"):
        picks[col] = code_text(picks[col], f"picks.{col}") if col in picks else ""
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
    used = picks[["resource_id"]].assign(key=key, kind=kind, time=ns)[use]
    ids = used.drop_duplicates()["resource_id"]
    twice = ids[(ids != "") & ids.duplicated()]
    if len(twice):
        raise ValueError(
            f"picks: different picks have one resource_id, {twice.iloc[0]!r}"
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
