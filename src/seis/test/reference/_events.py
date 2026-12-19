"""
ObsPy-object helpers of the reference wrappers: a pick table, read on the
event-table path (`seis.core.tables`, `seis.core.select`) so
there is one rule for each, and result objects made directly (ObsPy
constructors, with the ids, method and creation info of
`seis.core.tables.new_rows()`).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.core.event import (
    Arrival,
    Comment,
    CreationInfo,
    Event,
    Origin,
    OriginQuality,
    ResourceIdentifier,
)

import seis
from seis.core import _objects, select, tables
from seis.core._keys import id_string
from seis.core._uncertainty import standard_deviation
from seis.core.times import to_utcdatetimes

PICK_COLUMNS = [
    "event_index",
    "event_id",
    "pick_id",
    "network",
    "station",
    "location",
    "channel",
    "phase",
    "phase_hint",
    "time",
    "polarity",
    "onset",
    "uncertainty",
    "time_weight",
]


def reference_origin(event: Event) -> Origin | None:
    """
    The event's preferred origin if it is one of the event's own origins
    (by id), else its last origin, None without any: ObsPy's
    ``preferred_origin`` follows the id to any origin in memory, even
    another event's.
    """
    want = id_string(event.preferred_origin_id)
    for origin in event.origins:
        if want and id_string(origin.resource_id) == want:
            return origin
    return event.origins[-1] if event.origins else None


def _none(values) -> list:
    return [v if v else None for v in values]


def pick_table(catalog, phases=("P", "S"), *, need_origin: bool = True) -> pd.DataFrame:
    """
    One row per pick of the given phases.

    The picks are those of `seis.core.select.phase_picks()` on the catalog's
    tables.

    Parameters
    ----------
    catalog : obspy.Catalog
        The catalog.
    phases : tuple of str, default ("P", "S")
        The phases of the picks to return.
    need_origin : bool, default True
        Passed to `seis.core.tables.to_tables()`: False keeps an event whose
        reference origin time cannot be held, for programs that do not read
        that origin.

    Returns
    -------
    pandas.DataFrame
        The columns of `PICK_COLUMNS`, with ``time`` as ``UTCDateTime`` and
        ``event_index`` the event's position in ``catalog.events``. ``phase``
        is P or S; ``phase_hint`` is the pick's hint, or the phase of the
        reference origin's arrival that uses the pick. Missing text is None.
        ``uncertainty`` is the shared derived uncertainty as one standard
        deviation (`seis.core._uncertainty.standard_deviation()` of its
        confidence level), as `seis.locate.nonlinloc.locate` takes it.

        Rows come in catalog order: ``event_index`` never decreases, and every
        row has an event (no -1). Within an event, picks keep their order.
        Events that `seis.core.tables.to_tables()` leaves out (with a
        warning) have no rows.
    """
    events = tables.events_of(catalog)
    picks = select.phase_picks(
        tables._read(catalog, brief=True, need_origin=need_origin), phases
    )
    index = pd.Index(_objects.event_keys(events)).get_indexer(picks["event_id"])
    ids = np.array([id_string(e.resource_id) for e in events], dtype=object)
    return pd.DataFrame(
        {
            "event_index": index,
            "event_id": ids[index] if len(index) else [],
            "pick_id": picks["resource_id"].to_numpy(dtype=object),
            "network": picks["network"].to_numpy(dtype=object),
            "station": picks["station"].to_numpy(dtype=object),
            "location": picks["location"].to_numpy(dtype=object),
            "channel": picks["channel"].to_numpy(dtype=object),
            "phase": picks["phase"].to_numpy(dtype=object),
            "phase_hint": _none(picks["phase_hint"].tolist()),
            "time": to_utcdatetimes(picks["time"].to_numpy()),
            "polarity": _none(picks["polarity"].tolist()),
            "onset": _none(picks["onset"].tolist()),
            "uncertainty": standard_deviation(
                picks["derived_uncertainty"].to_numpy(dtype=np.float64),
                picks["confidence_level"].to_numpy(dtype=np.float64),
            ),
            "time_weight": picks["time_weight"].to_numpy(dtype=np.float64),
        },
        columns=PICK_COLUMNS,
    )


def new_id(program: str, kind: str) -> ResourceIdentifier:
    """A new resource identifier (`seis.core.tables.new_ids()`)."""
    return ResourceIdentifier(tables.new_ids(program, kind, 1)[0])


def creation_info(program: str) -> CreationInfo:
    """Creation info of `seis.core.tables.new_rows()` as an ObsPy object."""
    return CreationInfo(
        author=f"seis/{program}",
        creation_time=UTCDateTime(),
        version=seis.__version__,
    )


def make_origin(
    program: str,
    *,
    time: UTCDateTime,
    latitude: float,
    longitude: float,
    depth: float,
    comments: list[str] | None = None,
    **kwargs,
) -> Origin:
    """
    A new ObsPy origin with the id, method and creation info of
    `seis.core.tables.new_rows()`; ``kwargs`` are further ``Origin``
    arguments (e.g. ``quality=OriginQuality(...)``, ``depth_type=...``;
    the id, method and creation info too).
    """
    kwargs.setdefault("resource_id", new_id(program, "origin"))
    kwargs.setdefault(
        "method_id", ResourceIdentifier(f"smi:local/seis/method/{program}")
    )
    kwargs.setdefault("creation_info", creation_info(program))
    origin = Origin(
        time=time,
        latitude=latitude,
        longitude=longitude,
        depth=depth,
        **kwargs,
    )
    for text in comments or []:
        origin.comments.append(Comment(text=text))
    return origin


def make_arrival(program: str, pick_id: str, phase: str, **kwargs) -> Arrival:
    """
    A new ObsPy arrival referencing a pick, with the id and creation info
    of `seis.core.tables.new_rows()`; ``kwargs`` are further
    ``Arrival`` arguments (the id and creation info too), None and NaN
    meaning missing.
    """
    clean = {
        k: v
        for k, v in kwargs.items()
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    }
    clean.setdefault("resource_id", new_id(program, "arrival"))
    clean.setdefault("creation_info", creation_info(program))
    return Arrival(pick_id=ResourceIdentifier(id_string(pick_id)), phase=phase, **clean)


def attach_origin(event: Event, origin: Origin, preferred: bool = True) -> None:
    """Append an origin to an event and optionally make it preferred."""
    event.origins.append(origin)
    if preferred:
        event.preferred_origin_id = origin.resource_id


def origin_quality(
    origin: Origin, pick_stations: dict[str, tuple[str, str]], **kwargs
) -> OriginQuality:
    """
    Return an OriginQuality with phase and station counts of the origin's
    arrivals; ``pick_stations`` maps pick ids to (network, station).
    """
    used = [a for a in origin.arrivals if (a.time_weight is None or a.time_weight > 0)]
    stations = {pick_stations.get(id_string(a.pick_id)) for a in used} - {None}
    kwargs.setdefault("used_phase_count", len(used))
    kwargs.setdefault("associated_phase_count", len(origin.arrivals))
    kwargs.setdefault("used_station_count", len(stations))
    kwargs.setdefault(
        "associated_station_count",
        len(
            {pick_stations.get(id_string(a.pick_id)) for a in origin.arrivals} - {None}
        ),
    )
    return OriginQuality(**kwargs)
